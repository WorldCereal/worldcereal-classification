import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from matplotlib.figure import Figure
from prometheo.finetune import Hyperparams
from prometheo.finetune import _setup as _prometheo_setup
from prometheo.predictors import NODATAVALUE, Predictors
from prometheo.utils import device, seed_everything
from seaborn import heatmap
from sklearn.metrics import classification_report, confusion_matrix
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader

try:  # pragma: no cover - optional dependency
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover
    SummaryWriter = None  # type: ignore[misc,assignment]
from tqdm.auto import tqdm

from worldcereal.train import OUTLIER_COLUMNS
from worldcereal.train.data import collate_fn
from worldcereal.train.datasets import (
    SensorMaskingConfig,
    WorldCerealLabelledDataset,
    _is_missing_value,
)
from worldcereal.train.seasonal_head import SeasonalHeadOutput

ValidationImprovementCallback = Callable[[int, torch.nn.Module, float], None]


def _series_from_column(
    df: pd.DataFrame, column: Optional[str], default: float = 1.0
) -> pd.Series:
    """Return a numeric Series from *column*, falling back to *default*.

    If *column* is ``None`` or absent from *df*, a constant Series filled
    with *default* is returned so that downstream arithmetic (e.g.
    multiplicative sample weighting) always has a valid operand.
    """
    if column and column in df.columns:
        return pd.to_numeric(df[column], errors="coerce").fillna(default).astype(float)
    return pd.Series(default, index=df.index, dtype=float)


def _normalize_score(series: pd.Series) -> pd.Series:
    """Rescale 0-100 integer scores to 0-1 and clip to [0, 1].

    Uses a threshold of 1.5 to distinguish genuine 0-100 encoded scores
    from values already in [0, 1] that may slightly exceed 1.0 due to
    floating-point noise.  The final clip handles any residual overshoot.
    """
    if series.max() > 1.5:
        series = series / 100.0
    return series.clip(0.0, 1.0)


def attach_sample_weights(
    df: pd.DataFrame,
    split_name: str,
    quality_score_col: str,
    outlier_score_col: str,
    outlier_flag_col: str,
    outlier_drop_mode: Literal[
        "keep", "drop_candidate", "drop_suspect", "drop_flagged"
    ],
    output_col: str,
) -> pd.DataFrame:
    """Compute and attach a per-sample weight column to *df*.

    The final weight is the element-wise product of three independent factors,
    each in ``[0, 1]``, clipped to that range after multiplication:

        weight = quality_score × outlier_score × outlier_flag_mask

    **quality_score** – read from *quality_score_col*; reflects annotation
    confidence.  Scores on the 0–100 integer scale are automatically
    rescaled to ``[0, 1]``.  Missing column → defaults to 1.0 (no effect).

    **outlier_score** – read from *outlier_score_col*; a continuous confidence
    score produced by the outlier-detection pipeline.  Same scale handling as
    quality_score.  Missing column → defaults to 1.0.

    **outlier_flag_mask** – a hard binary gate derived from *outlier_flag_col*
    and *outlier_drop_mode* via :func:`identify_true_outliers`.  Samples
    whose flag exceeds the chosen severity threshold receive 0; all others
    receive 1.  Missing column → all samples treated as clean (mask = 1).

    Parameters
    ----------
    df : pd.DataFrame
        Input split DataFrame.  Must contain a ``sample_id`` column when
        *outlier_flag_col* is present.
    split_name : str
        Human-readable name of the split (e.g. ``"train"``, ``"val"``);
        used only for log messages.
    quality_score_col : str
        Column holding the annotation quality score.  Pass an absent name to
        disable quality-based down-weighting.
    outlier_score_col : str
        Column holding the continuous outlier confidence score.  Pass an
        absent name to disable score-based down-weighting.
    outlier_flag_col : str
        Column holding categorical outlier flags (e.g.
        ``"normal"``, ``"candidate"``, ``"suspect"``, ``"flagged"``).
        Pass an absent name to disable hard outlier gating.
    outlier_drop_mode : str
        Severity threshold forwarded to :func:`identify_true_outliers`.
        One of ``"keep"``, ``"drop_candidate"``, ``"drop_suspect"``, or
        ``"drop_flagged"``.
    output_col : str
        Name of the new weight column written to the returned DataFrame.

    Returns
    -------
    pd.DataFrame
        A copy of *df* with *output_col* added.  The original DataFrame is
        never modified in-place.  Weight stats (min / max / mean) are logged
        at ``INFO`` level.
    """
    quality = _normalize_score(_series_from_column(df, quality_score_col, default=1.0))
    outlier = _normalize_score(_series_from_column(df, outlier_score_col, default=1.0))
    zero_outlier_weights = (
        ~identify_true_outliers(df, split_name, outlier_flag_col, outlier_drop_mode)
    ).astype(float)  # Invert to get 1 for non-outliers, 0 for outliers
    combined = (quality * outlier * zero_outlier_weights).clip(0.0, 1.0)

    updated = df.copy()
    updated[output_col] = combined

    # Log percentage of zero weights and stats on non-zero weights
    zero_mask = combined == 0.0
    pct_zero = 100 * zero_mask.sum() / len(combined)
    non_zero = combined[~zero_mask]

    if len(non_zero) == 0:
        raise ValueError(
            f"{split_name}: all sample weights are 0.0 for {output_col}. "
            "Cannot proceed with training - check quality scores, outlier scores, "
            "and outlier drop settings."
        )

    stats = {
        "pct_zero": f"{pct_zero:.1f}%",
        "non_zero_min": float(non_zero.min()),
        "non_zero_max": float(non_zero.max()),
        "non_zero_mean": float(non_zero.mean()),
    }

    logger.info(f"{split_name} {output_col} stats: {stats}")
    return updated


def patch_lc_dataset_ct_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Copy ``quality_score_lc`` → ``quality_score_ct`` for LC-only datasets.

    LC-only datasets (``ref_id`` ending in ``_100`` or ``_101``) have
    ``quality_score_ct`` set to 0 by design — there is no crop-type
    annotation to score.  When training a downstream croptype head that
    includes a nocrop class, those samples would otherwise receive a
    weight of 0 and be silently discarded from val/test filtering,
    despite carrying valid landcover quality information.

    This patch replaces the sentinel 0 with the landcover quality score
    for those datasets only.  CT-dataset samples (``_110``) whose
    ``quality_score_ct`` is 0 due to e.g. an OSM road intersection are
    intentionally left untouched.
    """
    if "ref_id" not in df.columns or "quality_score_lc" not in df.columns:
        return df
    if "quality_score_ct" not in df.columns:
        return df
    is_lc_dataset = df["ref_id"].str.contains(r"_10[01]$", regex=True)
    n_patched = int(is_lc_dataset.sum())
    if n_patched:
        logger.info(
            f"Patching quality_score_ct → quality_score_lc for "
            f"{n_patched} LC-only samples (ref_id ending _100/_101)."
        )
        df = df.copy()
        df.loc[is_lc_dataset, "quality_score_ct"] = df.loc[
            is_lc_dataset, "quality_score_lc"
        ]
    return df


def identify_true_outliers(
    df: pd.DataFrame,
    split_name: str,
    outlier_col: str = OUTLIER_COLUMNS["LC_outlier_flag"],
    drop_level: Literal[
        "keep", "drop_candidate", "drop_suspect", "drop_flagged"
    ] = "drop_candidate",
) -> pd.Series:
    """Identify samples flagged as outliers from a split dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing sample records.
    split_name : str
        Name of the split (e.g., 'train', 'val', 'test') for logging purposes.
    outlier_col : str, optional
        Column name containing outlier flags. Default is the LC outlier column.
    drop_level : {'keep', 'drop_candidate', 'drop_suspect', 'drop_flagged'}
        Controls which flag values are considered outliers:

        - ``'keep'`` – no samples are considered outliers.
        - ``'drop_candidate'`` – only samples labelled ``'candidate'``.
        - ``'drop_suspect'`` – samples labelled ``'candidate'`` or ``'suspect'``.
        - ``'drop_flagged'`` – all of the above plus ``'flagged'``.

    Returns
    -------
    pd.Series
        Boolean Series with ``False`` for non-outlier samples and ``True`` for outliers.
    """
    if drop_level == "keep":
        logger.info(
            f"Outlier drop mode set to 'keep'; no samples will be treated as outliers in {split_name} split."
        )
        return pd.Series(False, index=df.index, dtype=bool)

    if outlier_col not in df.columns:
        logger.warning(
            f"Outlier drop requested but '{outlier_col}' column is missing in {split_name} split."
        )
        return pd.Series(False, index=df.index, dtype=bool)

    if drop_level == "drop_candidate":
        outliers = df[df[outlier_col] == "candidate"]["sample_id"].tolist()
    elif drop_level == "drop_suspect":
        outliers = df[df[outlier_col].isin(["candidate", "suspect"])][
            "sample_id"
        ].tolist()
    elif drop_level == "drop_flagged":
        outliers = df[df[outlier_col].isin(["candidate", "suspect", "flagged"])][
            "sample_id"
        ].tolist()
    else:
        raise ValueError(
            f"Invalid drop_level '{drop_level}'; must be one of ['drop_candidate', 'drop_suspect', 'drop_flagged']"
        )

    if len(outliers) > 0:
        logger.warning(
            f"Identified {len(outliers)} samples from {split_name} split "
            f"with outlier categories <= '{drop_level}'"
        )
    else:
        logger.info(
            f"No samples identified from {split_name} split for outlier level '{drop_level}'."
        )
    return df["sample_id"].isin(outliers)


def drop_zero_quality_samples(
    df: pd.DataFrame,
    split_name: str,
    quality_cols: Sequence[str],
) -> pd.DataFrame:
    """Hard-exclude samples where *all* quality scores are exactly 0.

    Samples with only one score at 0 (e.g. landcover-only datasets with
    ``quality_score_ct == 0``) are kept — the non-zero score is sufficient
    for the relevant task head.

    A quality score of 0 across the board typically indicates a
    fundamentally bad sample (e.g. road intersection) that should never
    contribute to training.
    """
    if df.empty:
        return df

    present_cols = [col for col in quality_cols if col in df.columns]
    if not present_cols:
        logger.info(
            f"{split_name}: no quality columns found ({quality_cols}); "
            "skipping zero-quality exclusion."
        )
        return df

    # Drop only when ALL quality scores are 0.
    # fillna(1.0): treat missing scores as "not zero" so a NaN alone
    # never causes a sample to be dropped — only explicit zeroes count.
    all_zero = pd.Series(True, index=df.index)
    for col in present_cols:
        scores = pd.to_numeric(df[col], errors="coerce").fillna(1.0)
        all_zero = all_zero & (scores == 0.0)

    n_dropped = int(all_zero.sum())
    if n_dropped > 0:
        logger.warning(
            f"{split_name}: dropping {n_dropped} samples where all quality "
            f"scores are zero in columns {present_cols}."
        )
        df = df[~all_zero].copy()
    else:
        logger.info(f"{split_name}: no samples with all-zero quality scores found.")
    return df


def filter_low_weight_eval_samples(
    df: pd.DataFrame,
    split_name: str,
    *,
    weight_cols: Sequence[str] = ("sample_weight_lc", "sample_weight_ct"),
    hard_floor: float = 0.5,
    percentile: float = 20.0,
    min_class_samples: int = 10,
    label_columns: Sequence[str] = ("landcover_label", "croptype_label"),
) -> pd.DataFrame:
    """Remove low-quality samples from val/test using a hybrid filter.

    A sample is *marked for removal* when **both** conditions hold:
      1. Its combined weight is below the ``percentile``-th percentile
         within its ref_id  (relatively bad within its dataset).
      2. Its combined weight is below ``hard_floor``
         (absolutely bad by a global standard).

    Before actually removing, a **class safety net** ensures that no
    label in ``label_columns`` drops below ``min_class_samples``.
    """
    if df.empty:
        return df

    present_weight_cols = [c for c in weight_cols if c in df.columns]
    if not present_weight_cols:
        logger.info(
            f"{split_name}: weight columns {list(weight_cols)} not found; "
            "skipping low-weight eval filtering."
        )
        return df

    # Combined weight = minimum across task-specific weights
    w = df[present_weight_cols].min(axis=1)

    # Per-ref_id percentile threshold
    pct_threshold = (
        df.assign(_w=w)
        .groupby("ref_id")["_w"]
        .transform(lambda s: np.percentile(s, percentile))
    )

    # Mark: relatively bad AND absolutely bad
    remove_mask = (w < pct_threshold) & (w < hard_floor)

    # Class safety net: protect classes that would drop below min_class_samples
    present_label_cols = [c for c in label_columns if c in df.columns]
    if present_label_cols and remove_mask.any():
        protected = pd.Series(False, index=df.index)
        for label_col in present_label_cols:
            labels = df[label_col].dropna()
            remaining_counts = df.loc[
                ~remove_mask & df[label_col].notna(), label_col
            ].value_counts()
            for cls_name in labels.unique():
                if remaining_counts.get(cls_name, 0) < min_class_samples:
                    # Protect all samples of this class from removal
                    class_mask = (df[label_col] == cls_name) & remove_mask
                    n_protected = int(class_mask.sum())
                    if n_protected > 0:
                        protected = protected | class_mask
                        logger.warning(
                            f"{split_name}: protecting {n_protected} sample(s) "
                            f"of class '{cls_name}' (col={label_col}) from removal "
                            f"to keep >= {min_class_samples} samples."
                        )
        remove_mask = remove_mask & ~protected

    n_removed = int(remove_mask.sum())
    if n_removed == 0:
        logger.info(
            f"{split_name}: no samples removed by low-weight eval filter "
            f"(floor={hard_floor}, pct={percentile})."
        )
        return df

    # --- Detailed logging ---
    removed_df = df[remove_mask]
    logger.warning(
        f"{split_name}: removing {n_removed}/{len(df)} samples "
        f"({100 * n_removed / len(df):.1f}%) with low combined weight "
        f"(floor={hard_floor}, percentile={percentile})."
    )

    # Per-ref_id breakdown
    ref_counts = removed_df["ref_id"].value_counts().sort_values(ascending=False)
    champion_ref = ref_counts.index[0]
    champion_count = int(ref_counts.iloc[0])
    logger.warning(
        f"{split_name}: top ref_id for removals: '{champion_ref}' "
        f"({champion_count} samples). "
        f"Total ref_ids affected: {len(ref_counts)}."
    )
    # Log up to top 15 ref_ids
    top_refs = ref_counts.head(15)
    logger.warning(
        f"{split_name}: per-ref_id removal counts (top 15):\n" + top_refs.to_string()
    )

    # Weight distribution of removed samples
    removed_weights = w[remove_mask]
    logger.info(
        f"{split_name}: removed samples weight stats: "
        f"min={removed_weights.min():.4f}, "
        f"max={removed_weights.max():.4f}, "
        f"mean={removed_weights.mean():.4f}, "
        f"median={removed_weights.median():.4f}"
    )

    return df[~remove_mask].copy()


def _compute_metrics_from_records(
    records: List[dict], label_order: Optional[Sequence[str]]
) -> Tuple[pd.DataFrame, Figure, Figure]:
    columns = ["class", "precision", "recall", "f1-score", "support"]
    labels: Optional[List[str]]
    if not records:
        df = pd.DataFrame(columns=columns)
        labels = list(label_order) if label_order else ["n/a"]
        cm = build_confusion_matrix_figure([], [], labels=labels, normalize=False)
        cm_norm = build_confusion_matrix_figure([], [], labels=labels, normalize=True)
        return df, cm, cm_norm

    y_true = [rec["target_class"] for rec in records]
    y_pred = [rec["pred_class"] for rec in records]
    labels = list(label_order) if label_order else None
    results = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    df = pd.DataFrame(results).transpose().reset_index()
    df.columns = pd.Index(columns)
    cm = build_confusion_matrix_figure(
        y_true,
        y_pred,
        labels=labels,
        normalize=False,
    )
    cm_norm = build_confusion_matrix_figure(
        y_true,
        y_pred,
        labels=labels,
        normalize=True,
    )
    return df, cm, cm_norm


def _records_to_scalar_metrics(records: List[dict]) -> dict[str, float]:
    if not records:
        return {}

    from sklearn.metrics import accuracy_score, f1_score

    y_true = [rec["target_class"] for rec in records]
    y_pred = [rec["pred_class"] for rec in records]

    try:
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "f1_weighted": f1_score(
                y_true, y_pred, average="weighted", zero_division=0
            ),
            "support": float(len(records)),
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Failed computing seasonal metrics: {exc}")
        return {}


def _records_to_regional_mean_f1(
    records: List[dict],
    min_support: int = 50,
) -> Optional[float]:
    """Unweighted mean of per-region macro F1 derived from prediction records.

    Groups records by their ``region`` field and averages the per-region macro
    F1 so every region counts equally.
    Records without region information (missing, NaN or "unknown") are
    ignored, as are regions with fewer than ``min_support`` records.
    """
    if not records:
        return None

    from sklearn.metrics import f1_score

    records_by_region: dict[str, List[dict]] = defaultdict(list)
    for rec in records:
        region = rec.get("region")
        if region is None or _is_missing_value(region) or str(region) == "unknown":
            continue
        records_by_region[str(region)].append(rec)

    regional_f1s: List[float] = []
    for region, region_records in records_by_region.items():
        if len(region_records) < min_support:
            continue
        y_true = [rec["target_class"] for rec in region_records]
        y_pred = [rec["pred_class"] for rec in region_records]
        try:
            regional_f1s.append(
                f1_score(y_true, y_pred, average="macro", zero_division=0)
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Failed computing macro F1 for region '{region}': {exc}")

    if len(regional_f1s) < 2:
        return None
    return float(np.mean(regional_f1s))


def _crop_false_positive_ratio(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    cropland_class_names: Sequence[str] = ("temporary_crops",),
) -> Optional[float]:
    """Share of true non-crop samples predicted as cropland: FP / (FP + TN).

    Cropland is the *set* ``cropland_class_names``, as defined by the user.
    Returns ``None`` when the ratio would be meaningless: no cropland
    class occurs in ``y_true`` (mismatched vocabulary), or there are no negatives.
    """
    positives = {str(c) for c in cropland_class_names}
    truths = [str(t) for t in y_true]
    if not any(t in positives for t in truths):
        logger.warning(
            f"crop_fpr skipped: none of the cropland classes {sorted(positives)} "
            "occur in the true labels."
        )
        return None

    negatives = [(t, p) for t, p in zip(truths, y_pred) if t not in positives]
    if not negatives:
        return None
    false_positives = sum(1 for _, p in negatives if str(p) in positives)
    return false_positives / len(negatives)


def _log_regional_metrics(
    records: List[dict],
    task_name: str,
    class_names: Optional[List[str]] = None,
    cropland_class_names: Optional[Sequence[str]] = None,
) -> None:
    """Log per-region macro F1 summary derived from prediction records.

    Groups records by the ``region`` field and logs a sorted table of
    macro-averaged precision, recall and F1 per region so that training
    logs reveal which regions are doing better or worse each epoch.
    Silently returns when no region information is present.

    ``cropland_class_names`` adds a per-region ``crop_fpr`` commission column
    (see :func:`_crop_false_positive_ratio`).
    """
    if not records:
        return
    df = pd.DataFrame(records)
    if "region" not in df.columns or df["region"].isna().all():
        logger.debug(
            f"{task_name}: no region information available; skipping regional metrics."
        )
        return

    region_col = df["region"].fillna("unknown")
    regions = sorted(region_col.unique())

    # Skip when all labels collapsed to a single bucket or everything is "unknown"
    # — the regional breakdown adds no information over the global metrics in that case.
    meaningful_regions = [r for r in regions if r != "unknown"]
    if len(meaningful_regions) <= 1:
        logger.debug(
            f"{task_name}: only {len(meaningful_regions)} meaningful region(s) "
            f"({regions}); skipping regional metrics."
        )
        return

    row_list = []
    for region in regions:
        mask = region_col == region
        region_df = df[mask]
        y_true = region_df["target_class"].tolist()
        y_pred = region_df["pred_class"].tolist()
        labels = list(class_names) if class_names else None
        report = classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        )
        macro = report.get("macro avg", {})
        row = {
            "region": region,
            "n_samples": len(region_df),
            "macro_f1": macro.get("f1-score", float("nan")),
            "macro_prec": macro.get("precision", float("nan")),
            "macro_recall": macro.get("recall", float("nan")),
        }

        if cropland_class_names:
            fpr = _crop_false_positive_ratio(y_true, y_pred, cropland_class_names)
            row["crop_fpr"] = fpr if fpr is not None else float("nan")
        row_list.append(row)
    if not row_list:
        return
    summary_df = pd.DataFrame(row_list).sort_values("macro_f1", ascending=False)
    logger.info(
        f"{task_name} regional metrics ({len(row_list)} regions):\n"
        + summary_df.to_string(index=False, float_format="{:.3f}".format)
    )


def plot_spatial_predictions(
    records: List[dict],
    task_name: str,
    output_path: Path,
    *,
    title: Optional[str] = None,
    min_count: int = 6,
) -> None:
    """Save a hexbin accuracy map showing local model performance spatially.

    Points are binned into a hexagonal grid; each hexagon is coloured by the
    fraction of correct predictions within it (red = 0 %, green = 100 %).
    Hexagons with fewer than *min_count* points are hidden so isolated pixels
    don't mislead.  The map is zoomed to the actual point extent with padding,
    so regional runs produce a useful close-up rather than an empty globe.

    ``matplotlib.hexbin`` with ``reduce_C_function=np.mean`` runs in a single
    vectorised call and handles >500 k points in well under a second.
    """
    if not records:
        return
    df = pd.DataFrame(records)
    df = df.dropna(subset=["lat", "lon"])
    if df.empty:
        logger.debug(
            f"{task_name}: no lat/lon coordinates in records; skipping spatial plot."
        )
        return

    n_total = len(df)
    acc = float(df["correct"].mean())

    # Compute padded extent from actual point locations
    lon_min, lon_max = df["lon"].min(), df["lon"].max()
    lat_min, lat_max = df["lat"].min(), df["lat"].max()
    lon_pad = max((lon_max - lon_min) * 0.08, 1.0)
    lat_pad = max((lat_max - lat_min) * 0.08, 1.0)
    x_min = max(lon_min - lon_pad, -180)
    x_max = min(lon_max + lon_pad, 180)
    y_min = max(lat_min - lat_pad, -90)
    y_max = min(lat_max + lat_pad, 90)

    # Scale figure width to the aspect ratio of the zoom window
    aspect = (x_max - x_min) / max(y_max - y_min, 0.01)
    fig_h = 9.0
    fig_w = min(max(fig_h * aspect, 6.0), 22.0)

    # Choose hexbin grid size that balances geographic resolution with point
    # density.  Two independent limits are computed and the smaller is used:
    #
    #   1. Geography limit – scales with the extent so global maps get finer
    #      grids than small regional tiles.
    #   2. Density limit – sqrt(n / min_count) ensures the *average* hex has at
    #      least min_count points, preventing the common failure mode where a
    #      small regional run with few samples produces an almost all-grey map
    #      because every cell falls below the threshold.
    #
    # The two limits are combined with min() so whichever is more restrictive
    # wins; a floor of 10 prevents degenerate 1×1 grids on tiny datasets.
    lon_span = x_max - x_min
    lat_span = y_max - y_min
    gridsize_geo = int((lon_span * 2.0 * lat_span * 2.0) ** 0.4)
    gridsize_density = int((n_total / max(min_count, 1)) ** 0.4)
    gridsize = max(10, min(300, gridsize_geo, gridsize_density))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # World background (geopandas naturalearth, optional)
    try:
        import geopandas as gpd  # noqa: PLC0415

        world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
        world.plot(ax=ax, color="#e8e8e8", edgecolor="white", linewidth=0.3, zorder=1)
    except Exception:  # noqa: BLE001
        ax.set_facecolor("#ddeeff")

    # Grey underlay: show all hexagons that have at least 1 point but fewer than
    # min_count, so sparse cells appear as grey rather than invisible.
    ax.hexbin(
        df["lon"],
        df["lat"],
        gridsize=gridsize,
        extent=(x_min, x_max, y_min, y_max),
        cmap="Greys",
        vmin=0,
        vmax=1,
        mincnt=1,
        linewidths=0.0,
        alpha=0.35,
        zorder=2,
    )

    # Hexbin: each cell coloured by mean(correct) in [0, 1] → red–yellow–green
    # Only drawn for cells with >= min_count points; sparse cells show as grey above.
    hb = ax.hexbin(
        df["lon"],
        df["lat"],
        C=df["correct"].values.astype(float),
        reduce_C_function=np.mean,
        gridsize=gridsize,
        extent=(x_min, x_max, y_min, y_max),
        cmap="RdYlGn",
        vmin=0.0,
        vmax=1.0,
        mincnt=min_count,
        linewidths=0.0,
        zorder=3,
    )
    logger.info(
        f"{task_name}: plotted spatial hexbin with gridsize={gridsize}, min_count={min_count}, "
        f"accuracy={acc:.3f}, n={n_total}"
    )

    cb = fig.colorbar(hb, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("Local accuracy", fontsize=9)
    cb.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cb.set_ticklabels(["0 %", "25 %", "50 %", "75 %", "100 %"])

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plot_title = title or task_name
    ax.set_title(
        f"{plot_title}  |  n={n_total:,}  |  global accuracy={acc:.3f}  "
        f"(hex grid={gridsize}, min_count={min_count})",
        fontsize=14,
    )
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved spatial accuracy map ({task_name}) → {output_path}")


def build_confusion_matrix_figure(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    labels: Optional[Sequence[str]] = None,
    normalize: bool = True,
    title: Optional[str] = None,
) -> Figure:
    """Render a confusion matrix heatmap."""

    if labels is not None:
        label_order = list(labels)
    else:
        combined = list(y_true) + list(y_pred)
        label_order = list(dict.fromkeys(combined)) if combined else []
    if not label_order:
        label_order = ["n/a"]

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=label_order,
        normalize="true" if normalize else None,
    )

    def _annot(value: float) -> str:
        if normalize:
            return f"{100 * value:.1f}%" if value > 0 else ""
        return f"{int(value)}" if value > 0 else ""

    max_label_length = max(len(str(label)) for label in label_order)
    base = max(len(label_order) * 0.7 + max_label_length * 0.15, 6)
    fig = plt.figure(figsize=(max(10, base), max(9, base - 1)))
    if title:
        plt.title(title)
    data = 100 * cm if normalize else cm
    annotations = np.asarray([_annot(x) for x in cm.flatten()]).reshape(cm.shape)
    ax = fig.add_subplot(111)
    heatmap(
        data,
        vmin=0,
        vmax=100 if normalize else None,
        annot=annotations,
        fmt="",
        xticklabels=label_order,
        yticklabels=label_order,
        linewidths=0.01,
        square=True,
        ax=ax,
    )
    ax.set_xticklabels(label_order, rotation=90)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Target")
    plt.tight_layout()
    return fig


class FocalLoss(nn.Module):
    def __init__(
        self,
        alpha=1,
        gamma=2.0,
        reduction="mean",
        ignore_index: Optional[int] = -100,
        label_smoothing: float = 0.0,
    ):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(
            inputs,
            targets,
            ignore_index=self.ignore_index,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class MulticlassWithCroplandAuxBCELoss(nn.Module):
    """
    Combines standard multiclass CrossEntropy with an auxiliary binary cropland loss.

    From logits z (shape [..., C]):
        z_pos = logsumexp(z[k] for k in pos_classes)
        z_neg = logsumexp(z[k] for k not in pos_classes)
        z_bin = z_pos - z_neg
        p_bin = sigmoid(z_bin)

    Total loss = ce_weight * CE + aux_weight * BCEWithLogits(z_bin, y_bin)

    y_bin = 1 if target in pos_classes else 0 (ignored if target == ignore_index).

    """

    def __init__(
        self,
        pos_class_indices: List[int],
        ce_weight: float = 1.0,
        aux_weight: float = 0.3,
        ignore_index: int = -100,
        pos_weight: Optional[float] = None,  # for BCE class imbalance
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.pos_class_indices = sorted(pos_class_indices)
        self.ce_weight = ce_weight
        self.aux_weight = aux_weight
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        self.pos_weight = (
            torch.tensor([pos_weight], dtype=torch.float32)
            if pos_weight is not None
            else None
        )

    def _binary_logit(self, logits: torch.Tensor) -> torch.Tensor:
        """
        logits: (..., C)
        returns: (...,) binary cropland logit
        """
        C = logits.shape[-1]
        device = logits.device
        pos_mask = torch.zeros(C, dtype=torch.bool, device=device)
        pos_mask[self.pos_class_indices] = True
        neg_mask = ~pos_mask

        z_pos = torch.logsumexp(logits[..., pos_mask], dim=-1)
        z_neg = torch.logsumexp(logits[..., neg_mask], dim=-1)
        return z_pos - z_neg  # binary logit

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        """
        logits: shape (B, C) or (B, T, C)
        targets: shape (B,) or (B, T,) with class indices
        """
        is_time = logits.dim() == 3  # (B, T, C)

        if is_time:
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = targets.view(B * T)
        else:
            logits_flat = logits
            targets_flat = targets

        # Multiclass CE
        ce_loss = F.cross_entropy(
            logits_flat,
            targets_flat,
            ignore_index=self.ignore_index,
            reduction="mean",
            label_smoothing=self.label_smoothing,
        )

        # Build binary targets (ignore positions with ignore_index)
        with torch.no_grad():
            valid_mask = (
                targets_flat != self.ignore_index
                if self.ignore_index is not None
                else torch.ones_like(targets_flat, dtype=torch.bool)
            )
            y_bin = torch.zeros_like(targets_flat, dtype=torch.float32)
            pos_set = set(self.pos_class_indices)
            pos_mask = torch.tensor(
                [t.item() in pos_set for t in targets_flat],
                dtype=torch.bool,
                device=targets_flat.device,
            )
            y_bin[pos_mask & valid_mask] = 1.0

        # Compute binary logit only on valid positions
        z_bin_all = self._binary_logit(logits_flat)  # shape (B*T,) or (B,)
        z_bin = z_bin_all[valid_mask]
        y_bin_valid = y_bin[valid_mask]

        if z_bin.numel() == 0:
            bce_loss = torch.tensor(0.0, device=logits.device)
        else:
            bce_loss_fn = nn.BCEWithLogitsLoss(
                pos_weight=self.pos_weight.to(logits.device)
                if self.pos_weight is not None
                else None
            )
            bce_loss = bce_loss_fn(z_bin, y_bin_valid)

        total_loss = self.ce_weight * ce_loss + self.aux_weight * bce_loss

        return total_loss


class SeasonalMultiTaskLoss(nn.Module):
    """Compute landcover and crop-type losses from SeasonalHeadOutput."""

    def __init__(
        self,
        landcover_classes: List[str],
        croptype_classes: List[str],
        *,
        ignore_index: int = NODATAVALUE,
        landcover_weight: float = 1.0,
        croptype_weight: float = 1.0,
        landcover_task_name: str = "landcover",
        croptype_task_name: str = "croptype",
        task_sample_weight_attrs: Optional[Mapping[str, str]] = None,
        sample_weight_clip: Optional[Tuple[float, float]] = None,
        sample_weight_default: float = 1.0,
        cropland_class_names: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()
        if not landcover_classes:
            raise ValueError("landcover_classes cannot be empty for seasonal loss")
        if not croptype_classes:
            raise ValueError("croptype_classes cannot be empty for seasonal loss")

        self.landcover_classes = landcover_classes
        self.croptype_classes = croptype_classes
        self.landcover_weight = landcover_weight
        self.croptype_weight = croptype_weight
        self.landcover_task_name = landcover_task_name
        self.croptype_task_name = croptype_task_name
        self._task_sample_weight_attrs = dict(task_sample_weight_attrs or {})
        self._sample_weight_clip = sample_weight_clip
        self._sample_weight_default = float(sample_weight_default)
        self.cropland_class_names = (
            list(cropland_class_names) if cropland_class_names is not None else []
        )

        self._lc_to_idx = {name: idx for idx, name in enumerate(landcover_classes)}
        self._ct_to_idx = {name: idx for idx, name in enumerate(croptype_classes)}

        self._ignore_index = ignore_index
        self._last_task_losses: dict[str, dict[str, float]] = {}
        self._last_croptype_supervision: dict[str, float] = {}

    @property
    def last_task_losses(self) -> Mapping[str, dict[str, float]]:
        return self._last_task_losses

    @property
    def last_croptype_supervision(self) -> Mapping[str, float]:
        return self._last_croptype_supervision

    def _task_weights_tensor(
        self,
        attrs: dict,
        task_name: str,
        batch_size: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        attr_key = self._task_sample_weight_attrs.get(task_name)
        if attr_key is None:
            return None

        attr_values = _ensure_list(attrs.get(attr_key), batch_size, fill=None)
        weights: List[float] = []
        for value in attr_values:
            if value is None or _is_missing_value(value):
                numeric = self._sample_weight_default
            else:
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    numeric = self._sample_weight_default
            weights.append(numeric)

        weight_tensor = torch.tensor(weights, device=device, dtype=torch.float32)
        if self._sample_weight_clip is not None:
            weight_tensor = torch.clamp(
                weight_tensor,
                min=self._sample_weight_clip[0],
                max=self._sample_weight_clip[1],
            )
        return torch.clamp(weight_tensor, min=1e-6)

    @staticmethod
    def _reduce_loss(
        per_sample_losses: torch.Tensor,
        sample_weights: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if per_sample_losses.numel() == 0:
            return torch.zeros(1, device=per_sample_losses.device, dtype=torch.float32)
        if sample_weights is None:
            return per_sample_losses.mean()
        total = torch.sum(sample_weights)
        if total <= 0:
            return per_sample_losses.mean()
        return torch.sum(per_sample_losses * sample_weights) / torch.clamp(
            total, min=1e-6
        )

    @staticmethod
    def _labels_to_indices(
        labels: List[Optional[Any]], mapping: Mapping[str, int]
    ) -> np.ndarray:
        """Map class-name labels to head indices; -1 for missing/unmapped."""
        out = np.full(len(labels), -1, dtype=np.int64)
        for i, value in enumerate(labels):
            if value is None or _is_missing_value(value):
                continue
            mapped = mapping.get(str(value))
            if mapped is not None:
                out[i] = mapped
        return out

    def forward(
        self,
        output: SeasonalHeadOutput,
        predictors: Predictors,
        attrs: dict,
    ) -> torch.Tensor:
        self._last_task_losses = {}
        self._last_croptype_supervision = {}
        batch_size = output.global_embedding.shape[0]
        device = output.global_embedding.device

        if attrs is None:
            raise ValueError("SeasonalMultiTaskLoss requires attrs from the DataLoader")

        landcover_labels: List[Optional[Any]] = _ensure_list(
            attrs.get("landcover_label"), batch_size, fill=None
        )
        croptype_labels: List[Optional[Any]] = _ensure_list(
            attrs.get("croptype_label"), batch_size, fill=None
        )
        label_tasks = _ensure_list(attrs.get("label_task"), batch_size, fill=None)

        lc_target_idx = self._labels_to_indices(landcover_labels, self._lc_to_idx)
        ct_target_idx = self._labels_to_indices(croptype_labels, self._ct_to_idx)

        # Task routing (mirrors the original per-sample logic): explicit
        # label_task wins; otherwise croptype when a croptype label is present,
        # landcover otherwise.
        task_is_lc = np.zeros(batch_size, dtype=bool)
        task_is_ct = np.zeros(batch_size, dtype=bool)
        for idx in range(batch_size):
            label_task = label_tasks[idx]
            if label_task is not None:
                name = str(label_task)
                task_is_lc[idx] = name == self.landcover_task_name
                task_is_ct[idx] = name == self.croptype_task_name
            elif croptype_labels[idx] is not None and not _is_missing_value(
                croptype_labels[idx]
            ):
                task_is_ct[idx] = True
            else:
                task_is_lc[idx] = True

        loss = torch.zeros(1, device=device, dtype=torch.float32)

        # Landcover pathway – only activate for samples explicitly routed to the LC
        # head.  When the SeasonalTaskBatchSampler is used, CT-assigned samples carry
        # label_task="croptype" so they are excluded here, preventing
        # cropland-class contamination of the LC supervision signal.
        lc_selected = np.flatnonzero(task_is_lc & (lc_target_idx >= 0))
        if lc_selected.size:
            if output.global_logits is None:
                raise ValueError(
                    "Seasonal head missing global logits for landcover supervision"
                )
            lc_index = torch.as_tensor(lc_selected, device=device, dtype=torch.long)
            logits = output.global_logits.index_select(0, lc_index)
            targets = torch.as_tensor(
                lc_target_idx[lc_selected], device=device, dtype=torch.long
            )
            per_sample_losses = F.cross_entropy(logits, targets, reduction="none")

            lc_weights = self._task_weights_tensor(
                attrs, self.landcover_task_name, batch_size, device
            )
            lc_sample_weights = lc_weights[lc_index] if lc_weights is not None else None
            branch_loss = self._reduce_loss(per_sample_losses, lc_sample_weights)
            loss = loss + self.landcover_weight * branch_loss

            effective_weight = (
                float(torch.sum(lc_sample_weights).item())
                if lc_sample_weights is not None
                else float(lc_selected.size)
            )
            scaled_loss = branch_loss * self.landcover_weight
            self._last_task_losses[self.landcover_task_name] = {
                "raw_loss": float(branch_loss.detach().item()),
                "scaled_loss": float(scaled_loss.detach().item()),
                "weight": max(effective_weight, 1e-8),
            }

        # Crop-type pathway
        ct_routed = np.flatnonzero(task_is_ct)
        eligible_croptype_samples = 0
        missing_representative_season = 0
        if ct_routed.size:
            if output.season_logits is None:
                raise ValueError(
                    "Seasonal head missing season logits for crop-type supervision"
                )

            candidates = _candidate_season_matrix(output, attrs, ct_routed)
            eligible = ct_target_idx[ct_routed] >= 0
            has_candidates = candidates.any(axis=1)
            eligible_croptype_samples = int(eligible.sum())
            missing_representative_season = int((eligible & ~has_candidates).sum())

            supervise = eligible & has_candidates
            if supervise.any():
                # (sample, season) pairs — one CE term per pair, exactly like
                # the original per-sample gather + concat.
                sub = candidates[supervise]
                pair_local, pair_season = np.nonzero(sub)
                pair_sample = ct_routed[supervise][pair_local]
                pair_sample_tensor = torch.as_tensor(
                    pair_sample, device=device, dtype=torch.long
                )

                logits = output.season_logits[
                    pair_sample_tensor,
                    torch.as_tensor(pair_season, device=device, dtype=torch.long),
                ]
                targets = torch.as_tensor(
                    ct_target_idx[pair_sample], device=device, dtype=torch.long
                )
                per_sample_losses = F.cross_entropy(logits, targets, reduction="none")

                ct_weights = self._task_weights_tensor(
                    attrs, self.croptype_task_name, batch_size, device
                )
                ct_sample_weights = (
                    ct_weights[pair_sample_tensor] if ct_weights is not None else None
                )
                branch_loss = self._reduce_loss(per_sample_losses, ct_sample_weights)
                loss = loss + self.croptype_weight * branch_loss

                effective_weight = (
                    float(torch.sum(ct_sample_weights).item())
                    if ct_sample_weights is not None
                    else float(len(pair_sample))
                )
                scaled_loss = branch_loss * self.croptype_weight
                self._last_task_losses[self.croptype_task_name] = {
                    "raw_loss": float(branch_loss.detach().item()),
                    "scaled_loss": float(scaled_loss.detach().item()),
                    "weight": max(effective_weight, 1e-8),
                }

        supervised_samples = max(
            eligible_croptype_samples - missing_representative_season, 0
        )
        stats: dict[str, float] = {
            "eligible_samples": float(eligible_croptype_samples),
            "missing_representative_season": float(missing_representative_season),
            "supervised_samples": float(supervised_samples),
        }
        if eligible_croptype_samples > 0:
            stats["missing_fraction"] = (
                missing_representative_season / eligible_croptype_samples
            )
        self._last_croptype_supervision = stats

        return loss


def _mirror_eliminated_sensors(
    train_config: SensorMaskingConfig,
) -> Optional[SensorMaskingConfig]:
    """Derive the evaluation masking implied by a training config.

    Only whole-sensor elimination carries over, so a model trained without a
    sensor is scored without it too. The stochastic knobs stay a training-time
    augmentation: a validation set masked differently on every epoch would make
    the checkpoint metric noisy and the selected checkpoint arbitrary.

    Returns None when the training config eliminates no sensor, i.e. when there
    is nothing to mirror.
    """
    if not train_config.enable:
        return None
    if not any(
        (
            train_config.s1_disabled,
            train_config.s2_disabled,
            train_config.meteo_disabled,
            train_config.dem_disabled,
        )
    ):
        return None
    return SensorMaskingConfig(
        enable=True,
        s1_full_dropout_prob=1.0 if train_config.s1_disabled else 0.0,
        s2_full_dropout_prob=1.0 if train_config.s2_disabled else 0.0,
        meteo_full_dropout_prob=1.0 if train_config.meteo_disabled else 0.0,
        dem_dropout_prob=1.0 if train_config.dem_disabled else 0.0,
    )


def prepare_training_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    num_timesteps: int = 12,
    timestep_freq: str = "month",
    augment: bool = True,
    time_explicit: bool = False,
    emit_label_tensor: bool = True,
    task_type: Literal["binary", "multiclass"] = "binary",
    num_outputs: int = 1,
    classes_list: Optional[List[str]] = None,
    train_masking_config: Optional[SensorMaskingConfig] = None,
    eval_masking_config: Optional[SensorMaskingConfig] = None,
    disable_latlon: bool = False,
    perturb_latlon_range: float = 0.0,
    snap_latlon_step: float = 0.0,
    label_jitter=0,
    label_window=0,
    train_min_season_coverage: float = 0.5,
    eval_min_season_coverage: float = 1.0,
    season_ids: Optional[Sequence[str]] = None,
    season_windows: Optional[Mapping] = None,
    region_column: str = "region",
    remove_samples_without_s1_s2: bool = False,
) -> Tuple[
    WorldCerealLabelledDataset, WorldCerealLabelledDataset, WorldCerealLabelledDataset
]:
    """
    Prepare training, validation, and test datasets for model training.

    This function creates WorldCerealLabelledDataset instances from provided dataframes.

    Parameters
    ----------
    train_df : pd.DataFrame
        DataFrame containing training data.
    val_df : pd.DataFrame
        DataFrame containing validation data.
    test_df : pd.DataFrame
        DataFrame containing test data.
    num_timesteps : int, default=12
        Number of timesteps to use for each sample.
    timestep_freq : str, default="month"
        Frequency of timesteps. Can be "month" or "dekad".
    augment : bool, default=True
        Whether to apply data augmentation to the training dataset.
    time_explicit : bool, default=False
        Whether to use explicit time features.
    emit_label_tensor : bool, default=True
        Whether to emit the label tensor in the dataset samples.
    task_type : Literal["binary", "multiclass"], default="binary"
        Type of classification task.
    num_outputs : int, default=1
        Number of output classes.
    classes_list : Optional[List[str]], default=None
        List of class names. If None, an empty list is used. Required for multiclass task.
    train_masking_config : Optional[SensorMaskingConfig], default=None
        Configuration for sensor masking applied to the **training** split.
    eval_masking_config : Optional[SensorMaskingConfig], default=None
        Configuration for sensor masking applied to the **validation and test**
        splits. When omitted it is derived from ``train_masking_config``, which
        mirrors whole-sensor elimination only, so a model trained without a
        sensor is scored without it. Pass it explicitly to eliminate further
        sensors at evaluation time; values should then be exactly 0.0 or 1.0,
        since stochastic dropout belongs in ``train_masking_config`` only.
    disable_latlon : bool, default=False
        Whether to omit latitude/longitude predictors from all splits. This is
        distinct from Prometheo's training-only ``latlon_dropout``.
    label_jitter : int, default=0
        Jittering true position of label(s). If 0, no jittering is applied.
    label_window : int, default=0
        Expanding true label in the neighboring window. If 0, no windowing is applied.
    train_min_season_coverage : float, default=0.5
        Minimum fraction of a season's composite slots that must be present in
        the selected 12-timestamp window for that season to contribute to the
        crop-type supervision signal in the **training** split. With augmentation
        enabled, the window can shift so that a season is only partially inside
        the window; a value of 0.5 retains the season as long as at least half
        its slots are available.
    eval_min_season_coverage : float, default=1.0
        Minimum fraction of a season's composite slots required for the
        **validation and test** splits.  The default of 1.0 (full coverage)
        works for seasonal windows that fit within the data's timestep count
        (e.g. tc-s1/tc-s2 at ~6 months), but may be unreachable for annual
        seasons or shorter seasons that span more timesteps than the data
        provides (e.g. 13 monthly slots vs 12-month data), causing nearly
        all samples to be silently dropped.  Lower this value (e.g. 0.8)
        when evaluating on such seasons.
    season_ids : Optional[Sequence[str]], default=None
        Season identifiers for crop-type supervision (e.g. ``("tc-s1", "tc-s2")``
        or ``("annual",)``).  When ``None`` the dataset falls back to
        ``GLOBAL_SEASON_IDS``.
    season_windows : Optional[Mapping], default=None
        Explicit season windows mapping season name to a ``(start, end)``
        datetime-like tuple.  Mutually exclusive with ``season_ids``—pass one
        or the other but never both.
    remove_samples_without_s1_s2 : bool, default=False
        Whether to remove samples that do not have both S1 and S2 data.

    Returns
    -------
    Tuple[InSeasonLabelledDataset, InSeasonLabelledDataset, InSeasonLabelledDataset]
        Tuple containing training, validation, and test datasets.
    """
    # A caller that disables a sensor for training must not be scored with it.
    # Deriving this here rather than in each training script means no caller can
    # forget it; passing eval_masking_config explicitly still overrides.
    if eval_masking_config is None and train_masking_config is not None:
        eval_masking_config = _mirror_eliminated_sensors(train_masking_config)

    train_ds = WorldCerealLabelledDataset(
        train_df,
        num_timesteps=num_timesteps,
        timestep_freq=timestep_freq,
        task_type=task_type,
        num_outputs=num_outputs,
        emit_label_tensor=emit_label_tensor,
        time_explicit=time_explicit,
        classes_list=classes_list if classes_list is not None else [],
        augment=augment,
        masking_config=train_masking_config,
        disable_latlon=disable_latlon,
        # both knobs are train-only: val/test pass augment=False and the dataset gates on it,
        # so they always see the true coordinate, which is what inference supplies
        perturb_latlon_range=perturb_latlon_range,
        snap_latlon_step=snap_latlon_step,
        label_jitter=label_jitter,
        label_window=label_window,
        min_season_coverage=train_min_season_coverage,
        season_ids=season_ids,
        season_windows=season_windows,
        region_column=region_column,
        remove_samples_without_s1_s2=remove_samples_without_s1_s2,
    )
    val_ds = WorldCerealLabelledDataset(
        val_df,
        num_timesteps=num_timesteps,
        timestep_freq=timestep_freq,
        task_type=task_type,
        num_outputs=num_outputs,
        emit_label_tensor=emit_label_tensor,
        time_explicit=time_explicit,
        classes_list=classes_list if classes_list is not None else [],
        augment=False,  # No augmentation for validation
        masking_config=eval_masking_config,  # Only sensor-disable mirroring
        disable_latlon=disable_latlon,
        label_jitter=0,  # No jittering for validation
        label_window=0,  # No windowing for validation
        min_season_coverage=eval_min_season_coverage,
        season_ids=season_ids,
        season_windows=season_windows,
        region_column=region_column,
        remove_samples_without_s1_s2=remove_samples_without_s1_s2,
    )
    test_ds = WorldCerealLabelledDataset(
        test_df,
        num_timesteps=num_timesteps,
        timestep_freq=timestep_freq,
        task_type=task_type,
        num_outputs=num_outputs,
        emit_label_tensor=emit_label_tensor,
        time_explicit=time_explicit,
        classes_list=classes_list if classes_list is not None else [],
        augment=False,  # No augmentation for testing
        masking_config=eval_masking_config,  # Only sensor-disable mirroring
        disable_latlon=disable_latlon,
        label_jitter=0,  # No jittering for testing
        label_window=0,  # No windowing for testing
        min_season_coverage=eval_min_season_coverage,
        season_ids=season_ids,
        season_windows=season_windows,
        region_column=region_column,
        remove_samples_without_s1_s2=remove_samples_without_s1_s2,
    )
    return train_ds, val_ds, test_ds


def evaluate_finetuned_model(
    finetuned_model,
    test_ds: WorldCerealLabelledDataset,
    num_workers: int,
    batch_size: int,
    time_explicit: bool = False,
    classes_list: Optional[List[str]] = None,
    *,
    seasonal_landcover_classes: Optional[List[str]] = None,
    seasonal_croptype_classes: Optional[List[str]] = None,
    cropland_class_names: Optional[Sequence[str]] = None,
    weight_threshold: float = 0.0,
) -> Union[dict, Tuple[pd.DataFrame, Figure, Figure]]:
    """Evaluate a fine-tuned model on a labelled dataset and report metrics.

    Parameters
    ----------
    finetuned_model : torch.nn.Module
        Model to evaluate; can emit logits or ``SeasonalHeadOutput``.
    test_ds : WorldCerealLabelledDataset
        Dataset containing samples and ground-truth labels.
    num_workers : int
        Number of workers for the evaluation ``DataLoader``.
    batch_size : int
        Batch size used during evaluation.
    time_explicit : bool, default False
        Whether the labels/logits are time-explicit, in which case only valid
        timesteps are scored.
    classes_list : Optional[List[str]]
        Mapping from class index to class name for multiclass/binary outputs.
    seasonal_landcover_classes : Optional[List[str]]
        Required when the model returns ``SeasonalHeadOutput``; names for the
        landcover logits.
    seasonal_croptype_classes : Optional[List[str]]
        Required when the model returns ``SeasonalHeadOutput``; names for the
        crop-type logits.
    cropland_class_names : Optional[Sequence[str]]
        Optional list of class names that should trigger cropland gating during
        seasonal evaluation.
    weight_threshold : float, default 0.0
        Samples whose task weight is at or below this value are excluded from
        metrics.  For seasonal heads ``sample_weight_lc`` gates landcover
        records and ``sample_weight_ct`` gates crop-type records independently.
        For standard (non-seasonal) heads the minimum of both available weight
        columns is used; samples at or below the threshold are skipped.

    Returns
    -------
    Union[dict, Tuple[pd.DataFrame, Figure, Figure]]
        Seasonal heads return a dictionary with per-task reports and confusion
        matrices. Standard heads return ``(results_df, cm, cm_norm)`` similar to
        ``sklearn.metrics.classification_report`` where each confusion matrix is a
        Matplotlib ``Figure`` instance.

    Raises
    ------
    ValueError
        If ``test_ds.task_type`` is unsupported or if seasonal outputs are
        encountered without the necessary class lists.
    """

    # Put model in eval mode
    finetuned_model.eval()

    # Construct the dataloader
    # Cap workers at 4: inference is bottlenecked on the forward pass in the
    # main process,
    eval_num_workers = min(num_workers, 4)
    val_dl = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,  # keep as False!
        num_workers=eval_num_workers,
        collate_fn=collate_fn,
    )
    assert isinstance(val_dl.sampler, torch.utils.data.SequentialSampler)

    # Run the model on the test set
    prob_batches: List[np.ndarray] = []
    pred_batches: List[np.ndarray] = []
    target_batches: List[np.ndarray] = []
    seasonal_mode = False
    seasonal_landcover_records: List[dict[str, Any]] = []
    seasonal_croptype_records: List[dict[str, Any]] = []
    croptype_gate_rejections = 0

    logger.info("Starting evaluation loop ...")
    for batch in tqdm(val_dl, desc="Evaluating", leave=False):
        predictors, attrs = _unpack_predictor_batch(batch)
        with torch.no_grad():
            model_output = _forward_with_optional_attrs(
                finetuned_model, predictors, attrs
            )
            if isinstance(model_output, SeasonalHeadOutput):
                if (
                    seasonal_landcover_classes is None
                    or seasonal_croptype_classes is None
                ):
                    raise ValueError(
                        "Seasonal evaluation requires landcover and crop-type class lists"
                    )
                batch_summary = summarize_seasonal_predictions(
                    model_output,
                    attrs or {},
                    seasonal_landcover_classes,
                    seasonal_croptype_classes,
                    cropland_class_names=cropland_class_names,
                    lc_weight_threshold=weight_threshold,
                    ct_weight_threshold=weight_threshold,
                )
                seasonal_landcover_records.extend(batch_summary["landcover"])
                seasonal_croptype_records.extend(batch_summary["croptype"])
                croptype_gate_rejections += batch_summary["croptype_gate_rejections"]
                seasonal_mode = True
                continue
            targets = predictors.label.cpu().numpy().astype(int)

            # Exclude samples whose combined task weight is at or below
            # weight_threshold before computing any metrics.
            _wm = _compute_weight_mask(
                attrs or {}, n_samples=targets.shape[0], threshold=weight_threshold
            )
            if not _wm.all():
                _wm_t = torch.as_tensor(_wm, device=model_output.device)
                model_output = model_output[_wm_t]
                targets = targets[_wm]

            if test_ds.task_type == "binary":
                probs = torch.sigmoid(model_output).cpu().numpy()
                preds = (probs > 0.5).astype(int)
            elif test_ds.task_type == "multiclass":
                probs_all = (
                    torch.softmax(model_output, dim=-1).cpu().numpy()
                )  # shape (B,T,C)

                preds = np.argmax(probs_all, axis=-1, keepdims=True)
                probs = np.max(probs_all, axis=-1, keepdims=True)

                preds = preds[targets != NODATAVALUE]
                probs = probs[targets != NODATAVALUE]
                probs_all = probs_all[(targets != NODATAVALUE)[..., -1], :]
                targets = targets[targets != NODATAVALUE]

            else:
                raise ValueError(f"Unsupported task type: {test_ds.task_type}")

            # Handle time-explicit predictions by filtering to valid timesteps only
            if time_explicit:
                # Create a mask that identifies where targets are valid (not NODATAVALUE)
                valid_mask = targets != NODATAVALUE

                # Flatten everything with masks to keep only valid predictions
                for i in range(targets.shape[0]):
                    sample_valid_mask = valid_mask[i].flatten()
                    if np.any(sample_valid_mask):
                        # Only include samples that have at least one valid target
                        sample_probs = probs[i].flatten()[sample_valid_mask]
                        sample_preds = preds[i].flatten()[sample_valid_mask]
                        sample_targets = targets[i].flatten()[sample_valid_mask]

                        prob_batches.append(sample_probs)
                        pred_batches.append(sample_preds)
                        target_batches.append(sample_targets)
            else:
                # For non-time-explicit, just flatten and add everything
                prob_batches.append(probs.flatten())
                pred_batches.append(preds.flatten())
                target_batches.append(targets.flatten())

    if seasonal_mode:
        landcover_df, landcover_cm, landcover_cm_norm = _compute_metrics_from_records(
            seasonal_landcover_records, seasonal_landcover_classes
        )
        croptype_df, croptype_cm, croptype_cm_norm = _compute_metrics_from_records(
            seasonal_croptype_records, seasonal_croptype_classes
        )
        _log_regional_metrics(
            seasonal_landcover_records,
            "landcover",
            seasonal_landcover_classes,
            cropland_class_names=cropland_class_names,
        )
        _log_regional_metrics(
            seasonal_croptype_records, "croptype", seasonal_croptype_classes
        )
        if croptype_gate_rejections:
            rejection_row = pd.DataFrame(
                [
                    {
                        "class": "croptype_gate_rejections",
                        "precision": np.nan,
                        "recall": np.nan,
                        "f1-score": np.nan,
                        "support": croptype_gate_rejections,
                    }
                ]
            )
            croptype_df = pd.concat([croptype_df, rejection_row], ignore_index=True)

        return {
            "landcover": {
                "results": landcover_df,
                "cm": landcover_cm,
                "cm_norm": landcover_cm_norm,
                "classes": seasonal_landcover_classes,
                "num_samples": len(seasonal_landcover_records),
                "records": seasonal_landcover_records,
            },
            "croptype": {
                "results": croptype_df,
                "cm": croptype_cm,
                "cm_norm": croptype_cm_norm,
                "classes": seasonal_croptype_classes,
                "num_samples": len(seasonal_croptype_records),
                "gate_rejections": croptype_gate_rejections,
                "records": seasonal_croptype_records,
            },
        }

    if time_explicit:
        all_preds_array = np.concatenate(pred_batches) if pred_batches else np.array([])
        all_targets_array = (
            np.concatenate(target_batches) if target_batches else np.array([])
        )
    else:
        all_preds_array = np.concatenate(pred_batches)
        all_targets_array = np.concatenate(target_batches)

    classes_to_use: Optional[List[str]] = None
    label_order: Optional[List[str]] = None

    # Map numeric indices to class names if necessary
    all_targets: List[Any]
    all_preds: List[Any]

    if test_ds.task_type == "multiclass" and classes_list:
        label_order = [str(cls) for cls in classes_list]
        all_targets_classes = np.array(
            [
                classes_list[x] if x != NODATAVALUE else "unknown"
                for x in all_targets_array
            ]
        )
        all_preds_classes = np.array([classes_list[x] for x in all_preds_array])

        # Remove any "unknown" targets before classification report
        valid_indices = all_targets_classes != "unknown"
        all_targets = all_targets_classes[valid_indices].tolist()
        all_preds = all_preds_classes[valid_indices].tolist()

    elif test_ds.task_type == "binary":
        # For binary classification, convert to class names
        all_targets = [
            "crop" if x > 0.5 else "not_crop" for x in all_targets_array.tolist()
        ]
        all_preds = [
            "crop" if x > 0.5 else "not_crop" for x in all_preds_array.tolist()
        ]
        classes_to_use = ["not_crop", "crop"]
        label_order = classes_to_use
    else:
        label_order = [str(cls) for cls in classes_list] if classes_list else None
        all_targets = all_targets_array.tolist()
        all_preds = all_preds_array.tolist()

    results = classification_report(
        all_targets,
        all_preds,
        labels=classes_to_use if test_ds.task_type == "binary" else None,
        output_dict=True,
        zero_division=0,
    )

    cm = build_confusion_matrix_figure(
        all_targets,
        all_preds,
        labels=label_order,
        normalize=False,
    )
    cm_norm = build_confusion_matrix_figure(
        all_targets,
        all_preds,
        labels=label_order,
        normalize=True,
    )

    results_df = pd.DataFrame(results).transpose().reset_index()
    results_df.columns = pd.Index(
        ["class", "precision", "recall", "f1-score", "support"]
    )

    return results_df, cm, cm_norm


def compute_validation_metrics(
    val_preds: torch.Tensor, val_targets: torch.Tensor, task_type: Optional[str]
) -> tuple[dict, str]:
    """Compute standard classification metrics for validation set.

    Parameters
    ----------
    val_preds : torch.Tensor
        Concatenated model predictions (logits) for all validation samples with ignored labels removed.
        Shape (N,) for binary or (N, C) for multiclass.
    val_targets : torch.Tensor
        Concatenated ground truth targets with ignored labels removed. Shape (N,).
    task_type : Optional[str]
        Either 'binary', 'multiclass' or None. If not recognized metrics are skipped.

    Returns
    -------
    metrics_dict : dict
        Dictionary containing accuracy, macro_f1, weighted_f1 (keys absent if computation failed).
    metrics_str : str
        Pre-formatted string for console logging.

    Notes
    -----
    This helper is designed for easy future expansion (e.g., adding per-class F1, confusion matrix
    serialization, binary-specific metrics like precision/recall for the positive class, or figure logging).
    """
    metrics: dict[str, float] = {}
    metrics_str = ""
    if task_type not in {"binary", "multiclass"}:
        return metrics, metrics_str

    from sklearn.metrics import accuracy_score, f1_score

    if val_targets.numel() == 0:
        logger.warning(
            "Empty validation targets encountered; skipping metrics computation."
        )
        return metrics, metrics_str

    if task_type == "binary":
        probs = torch.sigmoid(val_preds).detach().cpu().numpy()
        preds_np = (probs > 0.5).astype(int)
        targets_np = val_targets.detach().cpu().numpy().astype(int)
    else:  # multiclass
        preds_np = torch.argmax(val_preds, dim=-1).detach().cpu().numpy().astype(int)
        targets_np = val_targets.detach().cpu().numpy().astype(int)

    try:
        acc = accuracy_score(targets_np, preds_np)
        f1_macro = f1_score(targets_np, preds_np, average="macro", zero_division=0)
        f1_weighted = f1_score(
            targets_np, preds_np, average="weighted", zero_division=0
        )
        metrics.update(
            {
                "accuracy": acc,
                "f1_macro": f1_macro,
                "f1_weighted": f1_weighted,
            }
        )
        metrics_str = f" | Acc: {acc:.4f} | F1(macro): {f1_macro:.4f} | F1(weighted): {f1_weighted:.4f}"
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Failed computing validation metrics: {e}")
    return metrics, metrics_str


def _unpack_predictor_batch(batch: Any) -> Tuple[Predictors, dict]:
    """Normalize DataLoader outputs so callers always receive Predictors + attrs."""

    if isinstance(batch, Predictors):
        return batch, {}

    if isinstance(batch, tuple):
        if len(batch) == 2 and isinstance(batch[0], Predictors):
            attrs = batch[1] if isinstance(batch[1], dict) else {}
            return batch[0], attrs
        if len(batch) == 1:
            return _unpack_predictor_batch(batch[0])

    if isinstance(batch, list) and batch:
        return _unpack_predictor_batch(tuple(batch))

    if isinstance(batch, dict):
        return Predictors(**batch), {}

    raise TypeError(f"Unsupported batch type from DataLoader: {type(batch)}")


def _forward_with_optional_attrs(
    model: torch.nn.Module, predictors: Predictors, attrs: Optional[dict]
):
    """Attempt to call model with attrs; gracefully fallback when unsupported."""

    if attrs:
        try:
            return model(predictors, attrs=attrs)
        except TypeError as exc:  # model might not accept attrs
            if "unexpected keyword argument 'attrs'" not in str(exc):
                raise
    return model(predictors)


def _ensure_list(value, expected_len: int, fill=None) -> List:
    """Normalize assorted attr containers (list/np/tensor) into Python lists."""

    if value is None:
        return [fill] * expected_len

    if isinstance(value, list):
        result = value
    elif isinstance(value, tuple):
        result = list(value)
    elif isinstance(value, np.ndarray):
        result = value.tolist()
    elif torch.is_tensor(value):
        result = value.detach().cpu().tolist()
    else:
        result = list(value)

    if len(result) != expected_len:
        raise ValueError(
            f"Attribute list has length {len(result)}, expected {expected_len}"
        )
    return result


def _compute_weight_mask(
    attrs: dict,
    n_samples: int,
    threshold: float = 0.0,
) -> np.ndarray:
    """Return a boolean array of shape *(n_samples,)* marking valid samples.

    A sample is considered valid when its combined sample weight is *strictly
    above* ``threshold``.  The combined weight is the element-wise minimum of
    ``sample_weight_lc`` and ``sample_weight_ct``, whichever keys are present
    in *attrs*.  When neither key is present all samples are considered valid
    (mask of all ``True``).
    """
    weights = np.ones(n_samples, dtype=float)
    for key in ("sample_weight_lc", "sample_weight_ct"):
        val = attrs.get(key)
        if val is None:
            continue
        if torch.is_tensor(val):
            w = val.detach().cpu().numpy().flatten().astype(float)
        else:
            w = np.asarray(val, dtype=float).flatten()
        if w.shape[0] == n_samples:
            weights = np.minimum(weights, w)
    return weights > threshold


def _to_cpu_bool_array(value) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy().astype(bool)
    return np.asarray(value, dtype=bool)


def _candidate_season_matrix(
    output: SeasonalHeadOutput,
    attrs: dict,
    sample_indices: np.ndarray,
) -> np.ndarray:
    """Boolean (n_samples, n_seasons) matrix of candidate seasons per sample.

    A sample's candidates are the seasons flagged in ``in_seasons`` when any
    flag is set; otherwise the seasons whose mask covers the (clipped)
    ``valid_position`` timestep. Computed on CPU with numpy so callers avoid
    per-sample GPU synchronisation.
    """
    season_masks = _to_cpu_bool_array(output.season_masks)

    valid_position = attrs.get("valid_position")
    if valid_position is None:
        raise ValueError(
            "valid_position must be present in attrs for seasonal operations"
        )
    if torch.is_tensor(valid_position):
        vp = valid_position.detach().cpu().numpy().astype(np.int64)
    else:
        vp = np.asarray(valid_position, dtype=np.int64)

    num_timesteps = season_masks.shape[-1]
    sel = np.asarray(sample_indices, dtype=np.int64)
    vp_sel = np.clip(vp[sel], 0, num_timesteps - 1)
    mask_at_vp = season_masks[sel, :, vp_sel]  # (n, S)

    in_seasons = attrs.get("in_seasons")
    if in_seasons is not None:
        ins = _to_cpu_bool_array(in_seasons)
        if ins.ndim == 1:
            ins = ins[None, :]
        ins_sel = ins[sel]
        use_ins = ins_sel.any(axis=1)
        return np.where(use_ins[:, None], ins_sel, mask_at_vp)
    return mask_at_vp


def _select_representative_season(
    output: SeasonalHeadOutput,
    attrs: dict,
    sample_indices: List[int],
    *,
    allow_multiple: bool = True,
) -> Union[torch.Tensor, List[List[int]]]:
    """Choose one or more season indices per sample using metadata cues.

    When ``allow_multiple`` is True the function returns a ``List[List[int]]`` where
    each inner list enumerates all seasons whose masks overlap the label date. When
    False it falls back to a single representative per sample and returns a
    tensor of indices, matching the previous behavior expected by evaluation utilities.
    """

    candidates = _candidate_season_matrix(
        output, attrs, np.asarray(sample_indices, dtype=np.int64)
    )
    selections: List[List[int]] = [np.flatnonzero(row).tolist() for row in candidates]

    if allow_multiple:
        return selections

    first_indices = [indices[0] for indices in selections if indices]
    if len(first_indices) != len(selections):
        logger.warning(
            "Dropping samples without representative season while returning tensor"
        )
    return torch.tensor(
        first_indices,
        device=output.global_embedding.device,
        dtype=torch.long,
    )


def summarize_seasonal_predictions(
    output: SeasonalHeadOutput,
    attrs: dict,
    landcover_classes: List[str],
    croptype_classes: List[str],
    *,
    cropland_class_names: Optional[Sequence[str]] = None,
    landcover_task_name: str = "landcover",
    croptype_task_name: str = "croptype",
    enforce_cropland_gate: bool = False,
    lc_weight_threshold: float = 0.0,
    ct_weight_threshold: float = 0.0,
) -> dict:
    """Convert seasonal logits into per-branch classification records.

    Returns dictionaries for landcover and crop-type predictions so that
    evaluation and inference code can independently consume whichever branch
    they need. When ``enforce_cropland_gate`` is True, crop-type predictions are
    only emitted if either the predicted or labelled landcover class belongs to
    ``cropland_class_names``.

    Samples whose ``sample_weight_lc`` (for landcover) or ``sample_weight_ct``
    (for crop-type) is at or below the respective threshold are excluded from
    the returned records.
    """

    batch_size = output.global_embedding.shape[0]
    landcover_labels = _ensure_list(attrs.get("landcover_label"), batch_size, fill=None)
    croptype_labels = _ensure_list(attrs.get("croptype_label"), batch_size, fill=None)
    label_tasks = _ensure_list(attrs.get("label_task"), batch_size, fill=None)
    lc_weights = _ensure_list(attrs.get("sample_weight_lc"), batch_size, fill=1.0)
    ct_weights = _ensure_list(attrs.get("sample_weight_ct"), batch_size, fill=1.0)

    tasks: List[str] = []
    for idx in range(batch_size):
        label_task = label_tasks[idx]
        if label_task is not None and not _is_missing_value(label_task):
            tasks.append(str(label_task))
        elif croptype_labels[idx] is not None and not _is_missing_value(
            croptype_labels[idx]
        ):
            tasks.append(croptype_task_name)
        else:
            tasks.append(landcover_task_name)

    landcover_records: List[dict] = []
    croptype_records: List[dict] = []
    croptype_gate_rejections = 0

    has_landcover_targets = any(
        label is not None and not _is_missing_value(label) for label in landcover_labels
    )

    # All prediction post-processing happens on detached CPU tensors: indexing
    # CUDA tensors per sample forces a device synchronisation per access, which
    # dominates evaluation time at large batch sizes.
    lc_probs: Optional[torch.Tensor] = None
    if output.global_logits is not None:
        lc_probs = torch.softmax(output.global_logits.detach().float().cpu(), dim=-1)
    elif has_landcover_targets:
        raise ValueError("Landcover supervision requested but global logits are None")

    landcover_pred_names: List[Optional[str]] = []
    if lc_probs is not None:
        for pred_idx in lc_probs.argmax(dim=-1).tolist():
            landcover_pred_names.append(landcover_classes[pred_idx])
    else:
        landcover_pred_names = [None] * batch_size

    landcover_indices = [
        idx
        for idx in range(batch_size)
        if landcover_labels[idx] is not None
        and not _is_missing_value(landcover_labels[idx])
        and str(landcover_labels[idx]) in landcover_classes
        and float(lc_weights[idx]) > lc_weight_threshold
    ]
    if lc_probs is not None:
        _lats = _ensure_list(attrs.get("lat"), batch_size, fill=None)
        _lons = _ensure_list(attrs.get("lon"), batch_size, fill=None)
        _sample_ids = _ensure_list(attrs.get("sample_id"), batch_size, fill=None)
        _ref_ids = _ensure_list(attrs.get("ref_id"), batch_size, fill=None)
        _regions = _ensure_list(attrs.get("region"), batch_size, fill=None)
        for sample_idx in landcover_indices:
            target_name = landcover_labels[sample_idx]
            probs = lc_probs[sample_idx]
            pred_class = landcover_pred_names[sample_idx]
            landcover_records.append(
                {
                    "pred_class": pred_class,
                    "target_class": str(target_name),
                    "prob": float(torch.max(probs).item()),
                    "correct": int(pred_class == str(target_name)),
                    "lat": _lats[sample_idx],
                    "lon": _lons[sample_idx],
                    "sample_id": _sample_ids[sample_idx],
                    "ref_id": _ref_ids[sample_idx],
                    "region": _regions[sample_idx],
                }
            )

    source_cropland_names = (
        list(cropland_class_names) if cropland_class_names is not None else []
    )
    cropland_set = {
        str(name) for name in source_cropland_names if not _is_missing_value(name)
    }
    gating_enabled = enforce_cropland_gate and bool(cropland_set)
    croptype_indices = [
        idx for idx, task in enumerate(tasks) if task == croptype_task_name
    ]
    if croptype_indices:
        if output.season_logits is None:
            raise ValueError(
                "Seasonal head missing season logits for crop-type supervision"
            )
        season_logits_cpu = output.season_logits.detach().float().cpu()
        season_selection = _select_representative_season(
            output, attrs, croptype_indices, allow_multiple=True
        )
        for local_idx, sample_idx in enumerate(croptype_indices):
            target_name = croptype_labels[sample_idx]
            if _is_missing_value(target_name):
                continue
            if str(target_name) not in croptype_classes:
                continue
            if float(ct_weights[sample_idx]) <= ct_weight_threshold:
                continue

            if gating_enabled:
                landcover_target = landcover_labels[sample_idx]
                pred_landcover = landcover_pred_names[sample_idx]
                has_landcover_label = not _is_missing_value(landcover_target)

                pred_is_cropland = (
                    pred_landcover is not None and pred_landcover in cropland_set
                )
                label_is_cropland = (
                    has_landcover_label and str(landcover_target) in cropland_set
                )

                if not (pred_is_cropland or label_is_cropland):
                    croptype_gate_rejections += 1
                    continue

            seasons = season_selection[local_idx]
            if not seasons:
                continue

            season_ids = torch.as_tensor(seasons, dtype=torch.long)
            logits = season_logits_cpu[sample_idx, season_ids, :]
            if logits.dim() == 1:
                logits = logits.unsqueeze(0)

            probs = torch.softmax(logits, dim=-1).mean(dim=0)
            pred_idx = int(torch.argmax(probs).item())
            pred_class = croptype_classes[pred_idx]
            croptype_records.append(
                {
                    "pred_class": pred_class,
                    "target_class": str(target_name),
                    "prob": float(torch.max(probs).item()),
                    "correct": int(pred_class == str(target_name)),
                    "lat": _lats[sample_idx],
                    "lon": _lons[sample_idx],
                    "sample_id": _sample_ids[sample_idx],
                    "ref_id": _ref_ids[sample_idx],
                    "region": _regions[sample_idx],
                }
            )

    return {
        "landcover": landcover_records,
        "croptype": croptype_records,
        "croptype_gate_rejections": croptype_gate_rejections,
    }


def _compute_loss(
    loss_fn: torch.nn.Module,
    preds,
    predictors: Predictors,
    attrs: Optional[dict],
):
    """Route to the appropriate loss implementation and return masked outputs."""

    if isinstance(preds, SeasonalHeadOutput):
        loss = loss_fn(preds, predictors, attrs or {})
        return loss, None, None

    targets = predictors.label.to(device)
    if preds.dim() > 1 and preds.size(-1) > 1:
        targets = targets.long().squeeze(axis=-1)
    else:
        targets = targets.float()

    mask = targets != NODATAVALUE
    if not torch.any(mask):
        loss = torch.zeros(1, device=preds.device, dtype=preds.dtype)
        return loss, None, None

    masked_preds = preds[mask]
    masked_targets = targets[mask]
    loss = loss_fn(masked_preds, masked_targets)
    return loss, masked_preds.detach(), masked_targets.detach()


def run_finetuning(
    model: torch.nn.Module,
    train_dl: DataLoader,
    val_dl: DataLoader,
    experiment_name: str,
    output_dir: Union[Path, str],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    hyperparams: Hyperparams,
    loss_fn: torch.nn.Module,
    *,
    setup_logging: bool = False,
    freeze_layers: Optional[List[str]] = None,
    unfreeze_epoch: Optional[int] = None,
    on_validation_improved: Optional[ValidationImprovementCallback] = None,
    tensorboard_logdir: Optional[Union[Path, str]] = None,
    model_ema_alpha: float = 0.0,
    checkpoint_metric: Literal[
        "val_loss",
        "lc_f1",
        "ct_f1",
        "mean_f1",
        "regional_mean_f1",
        "lc_regional_f1",
        "ct_regional_f1",
    ] = "mean_f1",
    regional_f1_min_support: int = 50,
    baseline_scores: Optional[Dict[str, float]] = None,
):
    """Perform the training loop for fine-tuning a model.

    Parameters
    ----------

    Returns
    -------
    torch.nn.Module
        The trained model.
    """

    output_dir = Path(output_dir)
    _prometheo_setup(output_dir, experiment_name, setup_logging)
    seed_everything()

    train_loss = []
    val_loss = []
    best_loss = None
    best_ct_f1: Optional[float] = None
    best_lc_f1: Optional[float] = None
    best_mean_f1: Optional[float] = None
    best_regional_mean_f1: Optional[float] = None
    best_lc_regional_f1: Optional[float] = None
    best_ct_regional_f1: Optional[float] = None
    best_model_dict = None
    improved_over_baseline = False
    epochs_since_improvement = 0
    ema_model: Optional[torch.nn.Module] = (
        None  # EMA of model weights (used when model_ema_alpha > 0)
    )

    tb_writer: Optional[Any] = None
    if tensorboard_logdir:
        if SummaryWriter is None:
            logger.warning(
                "TensorBoard logging requested but torch.utils.tensorboard is unavailable. "
                "Install the 'tensorboard' package to enable logging."
            )
        else:
            tb_path = Path(tensorboard_logdir)
            tb_path.mkdir(parents=True, exist_ok=True)
            try:
                tb_writer = SummaryWriter(log_dir=str(tb_path))
                logger.info(f"TensorBoard logging enabled at {tb_path}")
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Failed to initialize TensorBoard writer: {exc}")
                tb_writer = None

    metrics_history_path = Path(output_dir) / f"{experiment_name}_val_history.jsonl"

    def _make_task_tracker() -> defaultdict:
        return defaultdict(lambda: {"total": 0.0, "weight": 0.0})

    def _accumulate_task_tracker(
        tracker: defaultdict,
        task_losses: Optional[Mapping[str, Mapping[str, float]]],
    ) -> None:
        if not task_losses:
            return
        for task_name, stats in task_losses.items():
            scaled_loss = stats.get("scaled_loss")
            if scaled_loss is None:
                scaled_loss = stats.get("raw_loss")
            weight = stats.get("weight", 0.0)
            if scaled_loss is None or weight <= 0.0:
                continue
            tracker[task_name]["total"] += float(scaled_loss) * float(weight)
            tracker[task_name]["weight"] += float(weight)

    def _finalize_task_tracker(tracker: defaultdict) -> dict[str, float]:
        result: dict[str, float] = {}
        for task_name, payload in tracker.items():
            weight = payload.get("weight", 0.0)
            if weight <= 0.0:
                continue
            result[task_name] = payload["total"] / max(weight, 1e-8)
        return result

    def _make_croptype_supervision_tracker() -> dict[str, float]:
        return {"eligible": 0.0, "missing": 0.0}

    def _accumulate_croptype_supervision_tracker(
        tracker: Optional[dict[str, float]],
        stats: Optional[Mapping[str, float]],
    ) -> None:
        if tracker is None or not stats:
            return
        tracker["eligible"] += float(stats.get("eligible_samples", 0.0))
        tracker["missing"] += float(stats.get("missing_representative_season", 0.0))

    def _finalize_croptype_supervision_tracker(
        tracker: Optional[dict[str, float]],
    ) -> dict[str, float]:
        if tracker is None:
            return {}
        eligible = tracker.get("eligible", 0.0)
        missing = tracker.get("missing", 0.0)
        supervised = max(eligible - missing, 0.0)
        fraction = missing / eligible if eligible > 0 else 0.0
        return {
            "eligible_samples": eligible,
            "missing_representative_season": missing,
            "supervised_samples": supervised,
            "missing_fraction": fraction,
        }

    # Track layers that were originally frozen
    originally_frozen_layers = set()

    track_croptype_supervision = isinstance(loss_fn, SeasonalMultiTaskLoss)
    # Hoisted here: loss_fn is constant for the entire run so these never change.
    seasonal_loss = loss_fn if isinstance(loss_fn, SeasonalMultiTaskLoss) else None
    seasonal_metrics_supported = seasonal_loss is not None
    # _effective_metric similarly depends only on checkpoint_metric and
    # seasonal_metrics_supported, both constant → compute once.
    _effective_metric = (
        checkpoint_metric
        if checkpoint_metric == "val_loss" or seasonal_metrics_supported
        else "val_loss"
    )
    if _effective_metric != checkpoint_metric:
        logger.warning(
            f"checkpoint_metric='{checkpoint_metric}' requires seasonal outputs but "
            "this model does not use SeasonalMultiTaskLoss; falling back to 'val_loss'."
        )

    # Define checkpoint paths
    best_ckpt_path = Path(output_dir) / f"{experiment_name}.pt"
    best_encoder_ckpt_path = Path(output_dir) / f"{experiment_name}_encoder.pt"

    def _save_best(epoch_idx: int, model: torch.nn.Module, best_val: float):
        """Persist best full-model checkpoint and encoder-only variant (head=None)."""
        # Save full model
        torch.save(model.state_dict(), best_ckpt_path)
        logger.debug(
            f"Saved best checkpoint (val_loss={best_val:.4f}) to {best_ckpt_path}"
        )

        # Save encoder-only
        if hasattr(model, "backbone") and isinstance(model.backbone, torch.nn.Module):
            torch.save(model.backbone.state_dict(), best_encoder_ckpt_path)
            logger.debug(
                f"Saved best encoder-only checkpoint to {best_encoder_ckpt_path}"
            )
        elif hasattr(model, "encoder") and isinstance(model.encoder, torch.nn.Module):
            torch.save(model.encoder.state_dict(), best_encoder_ckpt_path)
            logger.debug(
                f"Saved best encoder-only checkpoint to {best_encoder_ckpt_path}"
            )
        else:
            logger.warning(
                "Model does not have a recognized encoder or backbone. Skipping encoder-only checkpoint."
            )

    # Freeze specified layers initially
    if freeze_layers:
        for name, param in model.named_parameters():
            if any(layer in name for layer in freeze_layers):
                if not param.requires_grad:
                    originally_frozen_layers.add(name)
                param.requires_grad = False
                logger.info(f"Freezing layer: {name}")

    # Floor model selection at the pre-training scores. Otherwise every best_*
    # tracker starts at None, epoch 1 is always checkpointed however bad it is,
    # and a warm-started head-only run can only ever ship a degraded head.
    if baseline_scores:
        best_lc_f1 = baseline_scores.get("lc_f1")
        best_ct_f1 = baseline_scores.get("ct_f1")
        best_mean_f1 = baseline_scores.get("mean_f1")
        best_regional_mean_f1 = baseline_scores.get("regional_mean_f1")
        best_lc_regional_f1 = baseline_scores.get("lc_regional_f1")
        best_ct_regional_f1 = baseline_scores.get("ct_regional_f1")
        best_loss = baseline_scores.get("val_loss")
        best_model_dict = deepcopy(model.state_dict())

        _floor = {
            "lc_f1": best_lc_f1,
            "ct_f1": best_ct_f1,
            "mean_f1": best_mean_f1,
            "regional_mean_f1": best_regional_mean_f1,
            "lc_regional_f1": best_lc_regional_f1,
            "ct_regional_f1": best_ct_regional_f1,
            "val_loss": best_loss,
        }.get(_effective_metric)

        if _floor is None:
            logger.warning(
                f"Baseline floor requested but no pre-training value for "
                f"checkpoint_metric='{_effective_metric}'; model selection is "
                "unfloored and epoch 1 will be checkpointed unconditionally."
            )
        else:
            logger.info("=" * 66)
            logger.info(
                f"Model selection floored at the pre-training baseline: "
                f"{_effective_metric}={_floor:.4f}. Training must beat this to "
                "produce a checkpoint; otherwise the warm-start weights are kept."
            )
            logger.info("=" * 66)

        # Persist the warm start so a checkpoint exists even if nothing improves.
        _save_best(0, model, best_loss if best_loss is not None else float("nan"))

    for epoch in (pbar := tqdm(range(hyperparams.max_epochs), desc="Finetuning")):
        model.train()

        # Unfreezing logic
        if freeze_layers and epoch == unfreeze_epoch:
            for name, param in model.named_parameters():
                if name not in originally_frozen_layers and any(
                    layer in name for layer in freeze_layers
                ):
                    param.requires_grad = True
                    logger.info(f"Unfreezing layer: {name}")
            # Reset patience counter so early stopping has a full budget for the
            # full-model optimization regime (frozen-phase epochs don't consume it).
            logger.info(
                f"Patience counter reset at encoder unfreeze (epoch {epoch + 1}): "
                f"was {epochs_since_improvement}/{hyperparams.patience}."
            )
            epochs_since_improvement = 0
            if model_ema_alpha > 0.0:
                ema_model = None  # Restart EMA model for the new optimization regime.
                logger.info("EMA model reset at encoder unfreeze.")

        epoch_train_loss = 0.0
        train_task_tracker = _make_task_tracker()
        train_croptype_supervision = (
            _make_croptype_supervision_tracker() if track_croptype_supervision else None
        )

        logger.info("Starting training loop ...")
        for batch in tqdm(train_dl, desc="Training", leave=False):
            predictors, attrs = _unpack_predictor_batch(batch)
            optimizer.zero_grad()
            try:
                preds = _forward_with_optional_attrs(model, predictors, attrs)
            except ValueError as e:
                logger.error(f"Error during forward pass: {e}")
                # Save failing batch for debugging; never let the dump itself
                # mask the original error (e.g. unwritable path).
                try:
                    import pickle

                    debug_path = Path(output_dir) / "failing_batch_debug.pkl"
                    with open(debug_path, "wb") as f:
                        pickle.dump(
                            {
                                "predictors": predictors,
                                "attrs": attrs,
                            },
                            f,
                        )
                    logger.info(f"Failing batch saved to {debug_path}")
                except Exception as dump_exc:  # noqa: BLE001
                    logger.warning(f"Could not save failing batch: {dump_exc}")
                raise
            loss, _, _ = _compute_loss(loss_fn, preds, predictors, attrs)

            epoch_train_loss += loss.item()
            loss.backward()
            optimizer.step()

            _accumulate_task_tracker(
                train_task_tracker, getattr(loss_fn, "last_task_losses", None)
            )
            _accumulate_croptype_supervision_tracker(
                train_croptype_supervision,
                getattr(loss_fn, "last_croptype_supervision", None),
            )

        train_loss.append(epoch_train_loss / len(train_dl))

        # --- EMA model weight update ---
        if model_ema_alpha > 0.0:
            if ema_model is None:
                ema_model = deepcopy(model)
                for p in ema_model.parameters():
                    p.requires_grad_(False)
                logger.info(
                    f"EMA model initialised from epoch {epoch + 1} weights "
                    f"(alpha={model_ema_alpha})."
                )
            else:
                with torch.no_grad():
                    for ema_p, cur_p in zip(ema_model.parameters(), model.parameters()):
                        ema_p.copy_(
                            (1.0 - model_ema_alpha) * ema_p + model_ema_alpha * cur_p
                        )
                    # Keep buffers (e.g. BatchNorm running stats) in sync.
                    for ema_b, cur_b in zip(ema_model.buffers(), model.buffers()):
                        ema_b.copy_(cur_b)

        # Validate on the EMA model when available; fall back to the raw model.
        eval_model = ema_model if ema_model is not None else model
        eval_model.eval()
        val_task_tracker = _make_task_tracker()
        val_croptype_supervision = (
            _make_croptype_supervision_tracker() if track_croptype_supervision else None
        )
        weighted_loss_sum = 0.0
        weighted_count = 0.0
        fallback_loss_sum = 0.0
        fallback_batches = 0
        val_pred_chunks: List[torch.Tensor] = []
        val_target_chunks: List[torch.Tensor] = []
        seasonal_landcover_records: List[dict[str, Any]] = []
        seasonal_croptype_records: List[dict[str, Any]] = []
        seasonal_gate_rejections = 0

        logger.info("Starting validation loop ...")
        for batch in tqdm(val_dl, desc="Validating", leave=False):
            predictors, attrs = _unpack_predictor_batch(batch)
            with torch.no_grad():
                preds = _forward_with_optional_attrs(eval_model, predictors, attrs)
                loss_value, flat_preds, flat_targets = _compute_loss(
                    loss_fn, preds, predictors, attrs
                )
                if flat_preds is not None and flat_targets is not None:
                    chunk_weight = float(flat_targets.numel())
                    weighted_loss_sum += loss_value.item() * chunk_weight
                    weighted_count += chunk_weight
                    val_pred_chunks.append(flat_preds)
                    val_target_chunks.append(flat_targets)
                else:
                    fallback_loss_sum += loss_value.item()
                    fallback_batches += 1

                _accumulate_task_tracker(
                    val_task_tracker, getattr(loss_fn, "last_task_losses", None)
                )
                _accumulate_croptype_supervision_tracker(
                    val_croptype_supervision,
                    getattr(loss_fn, "last_croptype_supervision", None),
                )

                if seasonal_loss is not None and isinstance(preds, SeasonalHeadOutput):
                    try:
                        batch_summary = summarize_seasonal_predictions(
                            preds,
                            attrs or {},
                            seasonal_loss.landcover_classes,
                            seasonal_loss.croptype_classes,
                            cropland_class_names=getattr(
                                seasonal_loss, "cropland_class_names", None
                            ),
                            landcover_task_name=getattr(
                                seasonal_loss, "landcover_task_name", "landcover"
                            ),
                            croptype_task_name=getattr(
                                seasonal_loss, "croptype_task_name", "croptype"
                            ),
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            f"Failed summarizing seasonal predictions during validation: {exc}"
                        )
                    else:
                        seasonal_landcover_records.extend(batch_summary["landcover"])
                        seasonal_croptype_records.extend(batch_summary["croptype"])
                        seasonal_gate_rejections += batch_summary[
                            "croptype_gate_rejections"
                        ]

        if weighted_count > 0:
            current_val_loss = weighted_loss_sum / weighted_count
            val_preds = torch.cat(val_pred_chunks)
            val_targets = torch.cat(val_target_chunks)
        elif fallback_batches > 0:
            current_val_loss = fallback_loss_sum / fallback_batches
            val_preds = None
            val_targets = None
        else:
            current_val_loss = 0.0
            val_preds = None
            val_targets = None
        val_loss.append(current_val_loss)

        train_task_loss_avgs = _finalize_task_tracker(train_task_tracker)
        val_task_loss_avgs = _finalize_task_tracker(val_task_tracker)
        train_croptype_supervision_stats = _finalize_croptype_supervision_tracker(
            train_croptype_supervision
        )
        val_croptype_supervision_stats = _finalize_croptype_supervision_tracker(
            val_croptype_supervision
        )
        croptype_supervision_summary = None
        if track_croptype_supervision:
            croptype_supervision_summary = {
                "train": train_croptype_supervision_stats,
                "val": val_croptype_supervision_stats,
            }

        metrics_dict: dict[str, float] = {}
        if val_preds is not None and val_targets is not None:
            task_type = getattr(val_dl.dataset, "task_type", None)
            metrics_dict, _ = compute_validation_metrics(
                val_preds, val_targets, task_type
            )
        del val_preds, val_targets

        seasonal_metrics_flat: dict[str, float] = {}
        if seasonal_metrics_supported:
            lc_metrics = _records_to_scalar_metrics(seasonal_landcover_records)
            if lc_metrics:
                for key, value in lc_metrics.items():
                    seasonal_metrics_flat[f"landcover/{key}"] = value
            ct_metrics = _records_to_scalar_metrics(seasonal_croptype_records)
            if ct_metrics:
                for key, value in ct_metrics.items():
                    seasonal_metrics_flat[f"croptype/{key}"] = value

            # Unweighted mean of per-region macro F1.
            lc_regional_f1 = _records_to_regional_mean_f1(
                seasonal_landcover_records, min_support=regional_f1_min_support
            )
            if lc_regional_f1 is not None:
                seasonal_metrics_flat["landcover/regional_f1_macro"] = lc_regional_f1
            ct_regional_f1 = _records_to_regional_mean_f1(
                seasonal_croptype_records, min_support=regional_f1_min_support
            )
            if ct_regional_f1 is not None:
                seasonal_metrics_flat["croptype/regional_f1_macro"] = ct_regional_f1

            # Commission monitor: share of true non-crop validation samples
            # predicted as cropland (as the model itself defines cropland).
            # Monitoring only.
            lc_cropland_classes = getattr(seasonal_loss, "cropland_class_names", None)
            if lc_cropland_classes:
                lc_crop_fpr = _crop_false_positive_ratio(
                    [rec["target_class"] for rec in seasonal_landcover_records],
                    [rec["pred_class"] for rec in seasonal_landcover_records],
                    lc_cropland_classes,
                )
                if lc_crop_fpr is not None:
                    seasonal_metrics_flat["landcover/crop_fpr"] = lc_crop_fpr

            if seasonal_gate_rejections:
                total_attempts = seasonal_gate_rejections + len(
                    seasonal_croptype_records
                )
                seasonal_metrics_flat["croptype/gate_rejections"] = float(
                    seasonal_gate_rejections
                )
                if total_attempts > 0:
                    seasonal_metrics_flat["croptype/gate_rejection_rate"] = (
                        seasonal_gate_rejections / total_attempts
                    )

            # Regional metrics logging suppressed during validation loop; only logged for eval/test.
            # _log_regional_metrics(
            #     seasonal_landcover_records,
            #     f"[val epoch {epoch + 1}] landcover",
            #     seasonal_loss.landcover_classes if seasonal_loss is not None else None,
            # )
            # _log_regional_metrics(
            #     seasonal_croptype_records,
            #     f"[val epoch {epoch + 1}] croptype",
            #     seasonal_loss.croptype_classes if seasonal_loss is not None else None,
            # )

            _spatial_eval_dir = (
                Path(output_dir) / "intermediate_evals" / "spatial_evals"
            )
            plot_spatial_predictions(
                seasonal_landcover_records,
                f"val epoch {epoch + 1} landcover",
                _spatial_eval_dir / f"epoch{epoch + 1:03d}_val_landcover.png",
                title=f"Val Epoch {epoch + 1} – Landcover",
            )
            plot_spatial_predictions(
                seasonal_croptype_records,
                f"val epoch {epoch + 1} croptype",
                _spatial_eval_dir / f"epoch{epoch + 1:03d}_val_croptype.png",
                title=f"Val Epoch {epoch + 1} – Croptype",
            )

        del seasonal_landcover_records, seasonal_croptype_records
        del val_pred_chunks

        # max(): with layer-wise LR decay (param_groups_lrd) get_last_lr()
        # returns one value per param group in ascending order, so the max.
        lr_before_step = max(scheduler.get_last_lr())
        if isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
            scheduler.step(current_val_loss)
        else:
            scheduler.step()
        lr_after_step = max(scheduler.get_last_lr())
        if lr_after_step != lr_before_step:
            logger.info(
                f"Epoch {epoch + 1}: learning rate changed {lr_before_step:.2e} -> {lr_after_step:.2e}"
            )

        combined_metrics = dict(metrics_dict)
        combined_metrics.update(seasonal_metrics_flat)
        seasonal_metric_groups: dict[str, dict[str, float]] = {}
        if seasonal_metrics_flat:
            grouped: dict[str, dict[str, float]] = {}
            for metric_name, metric_value in seasonal_metrics_flat.items():
                parts = metric_name.split("/", 1)
                if len(parts) != 2:
                    continue
                branch, leaf = parts
                grouped.setdefault(leaf, {})[branch] = metric_value
            seasonal_metric_groups = grouped

        if tb_writer is not None:
            global_step = epoch + 1
            _loss_scalars: dict[str, float] = {
                "train": train_loss[-1],
                "val": current_val_loss,
            }
            tb_writer.add_scalars("loss", _loss_scalars, global_step)
            tb_writer.add_scalar("learning_rate", lr_after_step, global_step)
            tb_writer.add_scalar(
                "patience/epochs_since_improvement",
                epochs_since_improvement,
                global_step,
            )
            task_names = sorted(
                set(train_task_loss_avgs.keys()) | set(val_task_loss_avgs.keys())
            )
            for task_name in task_names:
                payload = {}
                if task_name in train_task_loss_avgs:
                    payload["train"] = train_task_loss_avgs[task_name]
                if task_name in val_task_loss_avgs:
                    payload["val"] = val_task_loss_avgs[task_name]
                if payload:
                    tb_writer.add_scalars(f"loss/{task_name}", payload, global_step)

            if croptype_supervision_summary is not None:
                train_sup = croptype_supervision_summary.get("train", {})
                val_sup = croptype_supervision_summary.get("val", {})
                frac_payload = {}
                if train_sup.get("eligible_samples", 0.0) > 0:
                    frac_payload["train"] = train_sup.get("missing_fraction", 0.0)
                if val_sup.get("eligible_samples", 0.0) > 0:
                    frac_payload["val"] = val_sup.get("missing_fraction", 0.0)
                if frac_payload:
                    tb_writer.add_scalars(
                        "croptype/missing_season_fraction", frac_payload, global_step
                    )

                count_payload = {}
                if train_sup.get("eligible_samples", 0.0) > 0:
                    count_payload["train"] = train_sup.get(
                        "missing_representative_season", 0.0
                    )
                if val_sup.get("eligible_samples", 0.0) > 0:
                    count_payload["val"] = val_sup.get(
                        "missing_representative_season", 0.0
                    )
                if count_payload:
                    tb_writer.add_scalars(
                        "croptype/missing_season_count", count_payload, global_step
                    )

            logged_suffixes = set()
            for metric_name, metric_value in combined_metrics.items():
                if metric_name in seasonal_metrics_flat:
                    continue
                tb_writer.add_scalar(
                    f"metrics/{metric_name}", metric_value, global_step
                )
                logged_suffixes.add(metric_name)
            for suffix, series in seasonal_metric_groups.items():
                tb_writer.add_scalars(f"metrics/{suffix}", series, global_step)
            tb_writer.flush()

        history_entry = {
            "epoch": epoch + 1,
            "train_loss": train_loss[-1],
            "val_loss": current_val_loss,
            "task_losses": {
                "train": train_task_loss_avgs,
                "val": val_task_loss_avgs,
            },
            "metrics": combined_metrics,
        }
        if croptype_supervision_summary is not None:
            history_entry["croptype_supervision"] = croptype_supervision_summary
        try:
            with metrics_history_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(history_entry) + "\n")
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"Failed to append validation metrics history at epoch {epoch + 1}: {exc}"
            )

        # --- Early stopping: patience resets only when the monitored metric improves ---
        cur_lc_f1 = seasonal_metrics_flat.get("landcover/f1_macro", -1.0)
        cur_ct_f1 = seasonal_metrics_flat.get("croptype/f1_macro", -1.0)
        # Clamp -1.0 sentinel (metric unavailable, e.g. all CT samples gate-rejected)
        # to 0.0 so the mean is not pulled negative when one head has no data.
        cur_mean_f1 = (max(0.0, cur_lc_f1) + max(0.0, cur_ct_f1)) / 2.0

        # Regional mean F1: per task, fall back to the global macro F1 when the
        # regional breakdown is unavailable.
        cur_lc_regional_f1 = seasonal_metrics_flat.get("landcover/regional_f1_macro")
        cur_ct_regional_f1 = seasonal_metrics_flat.get("croptype/regional_f1_macro")
        cur_regional_mean_f1 = (
            (
                cur_lc_regional_f1
                if cur_lc_regional_f1 is not None
                else max(0.0, cur_lc_f1)
            )
            + (
                cur_ct_regional_f1
                if cur_ct_regional_f1 is not None
                else max(0.0, cur_ct_f1)
            )
        ) / 2.0

        # Require a minimum improvement to avoid floating-point noise at the
        # 5th+ decimal place from resetting patience when the model is converged.
        _MIN_DELTA = 1e-5
        if _effective_metric == "lc_f1":
            loss_improved = best_lc_f1 is None or cur_lc_f1 - best_lc_f1 > _MIN_DELTA
        elif _effective_metric == "ct_f1":
            loss_improved = best_ct_f1 is None or cur_ct_f1 - best_ct_f1 > _MIN_DELTA
        elif _effective_metric == "mean_f1":
            loss_improved = (
                best_mean_f1 is None or cur_mean_f1 - best_mean_f1 > _MIN_DELTA
            )
        elif _effective_metric == "regional_mean_f1":
            loss_improved = (
                best_regional_mean_f1 is None
                or cur_regional_mean_f1 - best_regional_mean_f1 > _MIN_DELTA
            )
        elif _effective_metric == "lc_regional_f1":
            # Single-task regional metric: in a head-only run the frozen task's
            # regional F1 is constant and would halve the selection signal.
            _cur = (
                cur_lc_regional_f1
                if cur_lc_regional_f1 is not None
                else max(0.0, cur_lc_f1)
            )
            loss_improved = (
                best_lc_regional_f1 is None or _cur - best_lc_regional_f1 > _MIN_DELTA
            )
        elif _effective_metric == "ct_regional_f1":
            _cur = (
                cur_ct_regional_f1
                if cur_ct_regional_f1 is not None
                else max(0.0, cur_ct_f1)
            )
            loss_improved = (
                best_ct_regional_f1 is None or _cur - best_ct_regional_f1 > _MIN_DELTA
            )
        else:
            loss_improved = (
                best_loss is None or best_loss - current_val_loss > _MIN_DELTA
            )

        if loss_improved:
            best_loss = current_val_loss
            best_lc_f1 = cur_lc_f1
            best_ct_f1 = cur_ct_f1
            best_mean_f1 = cur_mean_f1
            best_regional_mean_f1 = cur_regional_mean_f1
            # A single-region run has no regional breakdown, so the selection metric
            # falls back to the global macro F1; store the value it compared against.
            if _effective_metric == "lc_regional_f1":
                best_lc_regional_f1 = _cur
            elif cur_lc_regional_f1 is not None:
                best_lc_regional_f1 = cur_lc_regional_f1
            if _effective_metric == "ct_regional_f1":
                best_ct_regional_f1 = _cur
            elif cur_ct_regional_f1 is not None:
                best_ct_regional_f1 = cur_ct_regional_f1
            epochs_since_improvement = 0
            if _effective_metric == "lc_f1":
                logger.info(
                    f"Epoch {epoch + 1}: val LC F1 improved to {cur_lc_f1:.4f} "
                    f"(val_loss={current_val_loss:.4f})"
                )
            elif _effective_metric == "ct_f1":
                logger.info(
                    f"Epoch {epoch + 1}: val CT F1 improved to {cur_ct_f1:.4f} "
                    f"(val_loss={current_val_loss:.4f})"
                )
            elif _effective_metric == "mean_f1":
                logger.info(
                    f"Epoch {epoch + 1}: val mean F1 improved to {cur_mean_f1:.4f} "
                    f"(lc={cur_lc_f1:.4f}, ct={cur_ct_f1:.4f}, val_loss={current_val_loss:.4f})"
                )
            elif _effective_metric == "regional_mean_f1":
                _lc_reg_str = (
                    f"{cur_lc_regional_f1:.4f}"
                    if cur_lc_regional_f1 is not None
                    else f"global {max(0.0, cur_lc_f1):.4f}"
                )
                _ct_reg_str = (
                    f"{cur_ct_regional_f1:.4f}"
                    if cur_ct_regional_f1 is not None
                    else f"global {max(0.0, cur_ct_f1):.4f}"
                )
                logger.info(
                    f"Epoch {epoch + 1}: val regional mean F1 improved to "
                    f"{cur_regional_mean_f1:.4f} (lc={_lc_reg_str}, ct={_ct_reg_str}, "
                    f"val_loss={current_val_loss:.4f})"
                )
            elif _effective_metric in ("lc_regional_f1", "ct_regional_f1"):
                _task = "LC" if _effective_metric == "lc_regional_f1" else "CT"
                _cur_reg = (
                    best_lc_regional_f1
                    if _effective_metric == "lc_regional_f1"
                    else best_ct_regional_f1
                )
                _glob = (
                    cur_lc_f1 if _effective_metric == "lc_regional_f1" else cur_ct_f1
                )
                logger.info(
                    f"Epoch {epoch + 1}: val {_task} regional F1 improved to "
                    f"{_cur_reg:.4f} (global macro F1={_glob:.4f}, "
                    f"val_loss={current_val_loss:.4f})"
                )
            else:
                logger.info(
                    f"Epoch {epoch + 1}: val loss improved to {current_val_loss:.4f}"
                )
        else:
            epochs_since_improvement += 1
            if epochs_since_improvement >= hyperparams.patience:
                logger.info("Early stopping!")
                break

        # Checkpoint is saved only when loss improves (primary metric).
        if loss_improved:
            _ckpt_model = ema_model if ema_model is not None else model
            # state_dict() returns references to the live parameter tensors,
            # which optimizer.step() / the EMA update keep mutating in place.
            # Deepcopy so this snapshot actually freezes the best weights;
            # otherwise the final load_state_dict() restores the *last* epoch,
            # not the best one, and final metrics diverge from the saved .pt.
            best_model_dict = deepcopy(_ckpt_model.state_dict())
            improved_over_baseline = True
            _ckpt_label = (
                f"EMA model (alpha={model_ema_alpha})"
                if ema_model is not None
                else "raw model"
            )
            logger.info("=" * 66)
            logger.info(
                f"Epoch {epoch + 1}: saving best checkpoint from {_ckpt_label} "
                f"(val_loss={current_val_loss:.4f})."
            )

            validation_context = {
                "epoch": epoch + 1,
                "train_loss": train_loss[-1],
                "val_loss": current_val_loss,
                "task_losses": {
                    "train": train_task_loss_avgs,
                    "val": val_task_loss_avgs,
                },
                "metrics": combined_metrics,
            }
            if croptype_supervision_summary is not None:
                validation_context["croptype_supervision"] = (
                    croptype_supervision_summary
                )
            setattr(_ckpt_model, "_last_validation_context", validation_context)

            # best_loss is guaranteed non-None here: on the first epoch
            # loss_improved is always True so best_loss is set before this block.
            # For all checkpoint_metric values, best_loss is always updated from
            # current_val_loss above, so the assert holds either way.
            assert best_loss is not None

            if on_validation_improved is not None:
                try:
                    on_validation_improved(epoch + 1, _ckpt_model, best_loss)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        f"Validation-improvement callback failed at epoch {epoch + 1}: {exc}"
                    )

            _save_best(epoch + 1, _ckpt_model, best_loss)

        _val_loss_str = f"{current_val_loss:.4f}"
        _f1_str = ""
        if cur_lc_f1 > 0 or cur_ct_f1 > 0:
            _f1_str = f" | F1 lc={cur_lc_f1:.3f} ct={cur_ct_f1:.3f}"
        if _effective_metric == "lc_f1":
            _best_str = f"{best_lc_f1:.3f} (lc_f1)" if best_lc_f1 is not None else "n/a"
        elif _effective_metric == "ct_f1":
            _best_str = f"{best_ct_f1:.3f} (ct_f1)" if best_ct_f1 is not None else "n/a"
        elif _effective_metric == "mean_f1":
            _best_str = (
                f"{best_mean_f1:.3f} (mean_f1)" if best_mean_f1 is not None else "n/a"
            )
        elif _effective_metric == "regional_mean_f1":
            _best_str = (
                f"{best_regional_mean_f1:.3f} (regional_mean_f1)"
                if best_regional_mean_f1 is not None
                else "n/a"
            )
        elif _effective_metric == "lc_regional_f1":
            _best_str = (
                f"{best_lc_regional_f1:.3f} (lc_regional_f1)"
                if best_lc_regional_f1 is not None
                else "n/a"
            )
        elif _effective_metric == "ct_regional_f1":
            _best_str = (
                f"{best_ct_regional_f1:.3f} (ct_regional_f1)"
                if best_ct_regional_f1 is not None
                else "n/a"
            )
        else:
            _best_str = f"{best_loss:.4f}" if best_loss is not None else "n/a"
        description = (
            f"Epoch {epoch + 1}/{hyperparams.max_epochs} | "
            f"Train Loss: {train_loss[-1]:.4f} | "
            f"Val Loss: {_val_loss_str} | "
            f"LR: {lr_after_step:.2e} | "
            f"Best: {_best_str}{_f1_str}"
        )

        description += (
            " (improved)"
            if epochs_since_improvement == 0
            else f" (no improvement for {epochs_since_improvement} epochs)"
        )

        pbar.set_description(description)
        pbar.set_postfix(lr=lr_after_step)
        logger.info(
            f"PROGRESS after Epoch {epoch + 1}/{hyperparams.max_epochs}: {description}"
        )  # Only log to file if console filters on "PROGRESS"

    assert best_model_dict is not None

    if baseline_scores and not improved_over_baseline:
        logger.warning("=" * 66)
        logger.warning(
            "NO EPOCH BEAT THE PRE-TRAINING BASELINE: returning the warm-start "
            "weights unchanged. Training did not help under this configuration -- "
            "check the balancing / augmentation / learning-rate settings before "
            "reading anything into the final metrics."
        )
        logger.warning("=" * 66)
        _restore_label = "warm-start (pre-training)"
    else:
        _restore_label = (
            f"EMA model (alpha={model_ema_alpha})"
            if model_ema_alpha > 0.0
            else "raw model"
        )
    logger.info(f"Restoring best {_restore_label} weights into model before returning.")
    model.load_state_dict(best_model_dict)
    model.eval()

    if tb_writer is not None:
        tb_writer.close()

    return model
