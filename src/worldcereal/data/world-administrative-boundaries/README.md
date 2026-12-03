# world-administrative-boundaries

`world-administrative-boundaries.geoparquet` is the polygon file WorldCereal joins sample
coordinates against to get `iso3`, country `name`, `continent` and `region`. The `region`
column is what the training files split on (northern / southern hemisphere), what the
regional mean F1 is averaged over, and what regional class multipliers are keyed by.

## 2026-11-27: Africa and South America re-regionalised

Africa is now three latitudinal bands and South America three sub-regions, countries assigned
whole. Nothing outside Africa and South America changed, and no other column changed.

| new region | countries (iso3) | why these |
|---|---|---|
| `Africa-Sahel` | ESH MRT MLI NER TCD SDN SEN GMB BFA CPV ERI DJI | one short summer rainy season; millet, sorghum, groundnut, plus irrigated schemes on the Nile and Senegal |
| `Africa-Equatorial` | GNB GIN SLE LBR CIV GHA TGO BEN NGA CMR CAF GNQ STP GAB COG COD SSD ETH SOM UGA KEN RWA BDI TZA SYC IOT | bimodal rainfall or one long season; maize, cassava, rice, banana; Ethiopian highland wheat and barley |
| `Africa-Southern` | AGO ZMB MWI MOZ ZWE MDG NAM BWA ZAF LSO SWZ MUS REU MYT COM | austral summer season (Nov–Apr); maize, soy, tobacco; irrigated winter wheat in South Africa |
| `Northern Africa` | TUN MAR DZA LBY EGY | unchanged meaning: Mediterranean winter cereals, which is what MENA was trained on |
| `SAm-SouthernCone` | ARG URY CHL FLK | temperate; summer soy and maize with a real winter wheat season |
| `SAm-Tropical` | BRA PRY BOL | tropical and subtropical; soy, maize, sugar cane, often double-cropped |
| `SAm-Andean-North` | PER ECU COL VEN GUY SUR GUF | Andean altitude gradients and the Guiana shield |

Five African polygons carry no `iso3` and were placed by name: `Abyei` and `Hala'ib Triangle`
to `Africa-Sahel`, `Ilemi Triangle` to `Africa-Equatorial`, `Glorioso Islands` to
`Africa-Southern`, `Ma'tan al-Sarra` stays `Northern Africa`.