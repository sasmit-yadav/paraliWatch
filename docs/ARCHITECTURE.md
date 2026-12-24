# Architecture

One Python package, one process, no database server (files only; SQLite for the optional
MLflow store). The full design (all phases) is in the
project design document; this page describes what exists in the repository today.

```
NASA FIRMS ──┐
geoBoundaries ├─> parali/pipeline ──> data/processed/*.parquet ──> parali/forecast ──> models/
Open-Meteo ──┘   (download, clean,     (fires, weather, grid,       (features, train,    eval/
                  H3 grid)              feature table)               compare, export)    data/demo/
                                                                                              │
OpenAQ (Delhi PM2.5) + Open-Meteo ──> parali/smoke ─────────────────────────────────────────┤
Sentinel-2 (AWS) + VIIRS labels ────> parali/detect/hidden ──────────────────────────────────┤
NASA FIRMS NRT (live) ──────────────> parali/live ──> data/live/ ────────────────────────────┤
                                                                                              │
                                                    browser <── parali/app (FastAPI + map) <─┘
```

## Packages

| Path | Responsibility |
| --- | --- |
| `parali/config.py` | Every setting: area, grid resolution, seasons, split years, source URLs |
| `parali/pipeline/download.py` | HTTP with retries, backoff on rate limits, cached downloads |
| `parali/pipeline/boundaries.py` | State and district polygons for Punjab and Haryana |
| `parali/pipeline/grid.py` | H3 cells covering the area, district per cell |
| `parali/pipeline/firms.py` | FIRMS archive (past seasons) and area API (live), cleaning rules |
| `parali/pipeline/weather.py` | Open-Meteo ERA5 daily weather per 0.5 degree point |
| `parali/pipeline/build.py` | Runs the steps above, caching each output |
| `parali/pipeline/places.py` | Village, block and tehsil names per cell from Census/LGD village boundaries -> `data/demo/places.parquet` |
| `parali/forecast/features.py` | Cell x day feature table; leak-free by construction (tested) |
| `parali/forecast/train.py` | LightGBM training, class-weight trial, calibration, SHAP reasons |
| `parali/forecast/compare.py` | Model-family comparison, bootstrap tests, ablation |
| `parali/forecast/metrics.py` | PR-AUC, fire capture @10%, reliability tables |
| `parali/forecast/report.py` | Writes `eval/RESULTS.md` and `eval/metrics.json` |
| `parali/forecast/export.py` | Writes the demo files the dashboard reads |
| `parali/forecast/satellites.py` | S-NPP vs S-NPP + NOAA-20 comparison; `--save` trains the two-satellite live model (`models/noaa20/`) |
| `parali/forecast/standin.py` | NOAA-20 in place of S-NPP, replayed on 2024 and 2025 with the saved model |
| `parali/forecast/evening.py`, `parali/detect/geostationary*.py` | Evening fires from the GK2A geostationary satellite, and whether they help the forecast (experiments) |
| `parali/forecast/wheat.py` | Wheat-residue season (1 Apr - 31 May) model with NASA POWER weather (`models/wheat/`) |
| `parali/forecast/challengers.py` | LambdaRank, CatBoost and random forest against production LightGBM |
| `parali/live.py` | Live mode: this season's fires (FIRMS near-real-time, S-NPP to 2 Nov 2026, then NOAA-20) and weather (Open-Meteo forecast) -> same features -> saved model -> `data/live/`, scored as outcomes arrive |
| `parali/app/seasons.py` | Which season to serve: the live one (rebuilt in the background) or the 2025 replay |
| `parali/app/` | FastAPI API; risk levels, district view, track record, place names (`store.py`); reasons in EN/HI/PA (`explain.py`); the district-first dashboard (`static/`: ES modules, self-hosted MapLibre and fonts) |
| `parali/smoke/` | Delhi PM2.5 from weather + wind-weighted upwind fires; fires' share; live outlook ([Smoke](SMOKE.md)) |
| `parali/detect/hidden.py` | Sentinel-2 study areas, change features, positive-unlabeled model, possible unreported burns ([Unreported burns](HIDDEN_FIRES.md)) |
| `parali/agents/llm.py` | Minimal client for any OpenAI-compatible chat endpoint (optional bulletin writer) |
| `parali/agents/bulletin.py` | LangGraph monitor -> analyst -> writer bulletin, regional or per district, EN/HI/PA, with number and script checks and approval |
| `parali/agents/mcp_server.py` | MCP server exposing 8 tools |
| `parali/ops/field.py` | Field reports ("what the team found") in SQLite |
| `parali/ops/notify.py` | Daily district bulletins by Telegram and email; in-app scheduler |
| `parali/forecast/foundation.py` | Chronos-Bolt zero-shot comparison |
| `parali/detect/` | Sentinel-2 access, Prithvi-EO-2.0 and U-Net burn-scar models, training, bootstrap comparison, Punjab check |
| `parali/ops/tracking.py` | MLflow tracking, model registry, champion/challenger rule |
| `parali/ops/drift.py` | Feature, prediction, label and calibration drift per season and per week |
| `deploy/vm/` | Settings and guide of the public server ([server guide](../deploy/vm/README.md)) |
| `deploy/huggingface/` | Space card and deploy script for a public demo |

## API

| Endpoint | Returns |
| --- | --- |
| `GET /api/meta?season=` | Mode (`live` or `replay`), available seasons, dates, default date, headline metrics, data freshness, whether approval and research layers are on, risk levels, basemap |
| `GET /api/live/status` | Background live rebuild: `off`, `updating`, `ok` or `error` |
| `GET /api/risk?date=&min_prob=` | GeoJSON hexagons with calibrated probability and daily rank |
| `GET /api/fires?date=&days=` | GeoJSON fire points |
| `GET /api/top?date=&n=&district=` | Highest-risk areas that day, region-wide or in one district, with level, block, tehsil and villages |
| `GET /api/district-list` | Districts with state and bounding box (the picker) |
| `GET /api/district-today?district=&date=` | High/medium/low area counts, expected fire areas, fires in the last 3 days and trend; region-wide without `district` |
| `GET /api/track-record?district=&date=&days=` | Of the areas flagged in the last days with known outcomes, how many burned |
| `GET /api/villages?district=` | Village points with names |
| `GET /api/season` | Per-day totals for the season: fires detected, expected fire cells, high-risk cells (timeline) |
| `GET /api/cell/{cell}?date=` | Probability, level, rank, block, tehsil, villages with coordinates, top 3 reasons (EN/HI/PA), 14-day history, what happened next |
| `GET /api/district-summary?date=` | Expected fire cells and high-risk cells per district |
| `GET /api/districts` | District boundaries |
| `GET /api/smoke?date=` | Delhi PM2.5 that day (measured and modelled), fires' share low-high, source districts, next 3 days, the season series |
| `GET /api/unreported?date=` | Possible unreported burns: each study area's latest Sentinel-2 window before the date, top 40 places per area, counts, study-area boxes |
| `GET /api/bulletin?date=&district=` | Agent-written bulletin (EN, HI, PA), regional or for one district, created as a draft; flags data changed since approval |
| `POST /api/bulletin/approve?date=&district=` | Record an official's approval (header `X-Approve-Token`) |
| `POST /api/field-report` / `GET /api/field-report?district=` | Store what a team found in an area / counts per district |
| `GET /docs` | Interactive API documentation (generated by FastAPI) |

Every data endpoint (risk, fires, top, season, cell, district summary, bulletin, approve) also
takes `?season=`. Without it the live season is served when one is built, otherwise the 2025
replay. See [Live mode](LIVE.md).

## Design choices

- **H3 hexagons instead of villages:** no village shapefiles needed, equal-area cells, and
  neighbours are one function call away.
- **Season split, never random rows:** prevents the model from learning a week's fires from the
  same week.
- **Matrices, not group-bys:** each season is a cells x days array, so rolling and neighbour sums
  are vectorised; building 1.2 million rows takes ~15 seconds.
- **Raw score for ranking, calibrated probability for display:** see `docs/MODEL_SELECTION.md`.
- **Vanilla JavaScript dashboard:** one HTML file and a few ES modules; MapLibre and the fonts are
  served by the app. Nothing to build. A framework can come later if the interface grows.
- **Precomputed forecasts:** the app serves files. A rebuild runs in its own process and swaps them, so
  the site stays up and a failed rebuild changes nothing.
- **Browser caching:** data URLs carry the build time and can be cached; the page, styles and scripts are
  checked on every visit, so all three always come from the same release.

## Dashboard design

The dashboard is a dark, high-contrast "control room" layout. The visual language is inspired
by NVIDIA's product pages: near-black surfaces, one lime accent colour, bold condensed uppercase
type and thin rules. It is a general look, not a copy: the [logo and icons](BRAND.md) are our own.

- **Colour has one job each.** The lime accent marks interface state only: the selected day,
  the selected cell, the active tab, buttons and focus. Risk uses a single orange ramp, brighter
  meaning riskier, checked as an ordinal palette against the dark map: monotone lightness,
  visible steps, lowest band above 2:1 contrast. Alert levels in the bulletin use the status
  colours plus a text label, never colour alone.
- **Dark basemap without a paid tile service.** The OpenStreetMap raster is desaturated and its
  brightness inverted in MapLibre's paint properties, so the risk colours stand out.
- **Time is the main control.** A season timeline (fires detected per day, from `/api/season`)
  sits above the map. Click or drag to jump; hover for that day's numbers. Play animates the
  season one day per second; the arrow keys step through days.
- **Three tabs instead of one long column:** Risk (selected cell with its reasons, top cells,
  possible unreported burns), Delhi air, Bulletin. Clicking a cell on the map opens its details on
  the Risk tab.
- **Delhi air chart:** one axis (µg/m³), measured days as dots, the model as a line (dashed for
  forecast days), the part added by fires shaded in the same orange as fire risk, India's
  24-hour standard (60) as a dashed reference, and a hover readout. The fires' share is always
  shown as a low-high range.
- **Places to check look different from fires:** possible unreported burns are hollow amber rings
  inside dashed study-area boxes, never the filled fire dots, and only the 40 most burn-like per
  area are drawn so the map stays a short list.
- **Headline numbers in the header** (fire capture at the top 10% of cells, PR-AUC, each against
  the best simple rule) come from `/api/meta`, so they always match the model being served.
- **Phone layout:** under 900 px the map and timeline come first, the tabs below, and the
  legend leaves the map.

Plain HTML, CSS and JavaScript modules, no build step. Fonts: Barlow and Barlow Condensed (SIL Open
Font Licence), served by the app.
