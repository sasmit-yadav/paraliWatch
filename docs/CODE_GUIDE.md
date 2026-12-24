# Code guide: every file in Parali Watch, what it does and how to explain it

This is the "open any file and explain it" companion to the [interview guide](INTERVIEW_GUIDE.md).
It walks through every source file in the order data flows through the system: settings, data
pipeline, features, model, app, live mode, smoke, satellite images, agents, operations, tests and
deployment. For each file: **what it is for, the key functions, why it is built that way, and the
question an interviewer is likely to ask about it.**

Line counts are approximate; everything is under `parali/` unless stated.

---

## 0. The whole system on one page

```
                       ┌─────────────── python -m parali data ───────────────┐
NASA FIRMS archives ──►│ pipeline/firms.py   clean + map each fire to an H3 cell │
geoBoundaries ────────►│ pipeline/boundaries.py + grid.py   2,455 hexagons      │──► data/processed/
Open-Meteo ERA5 ──────►│ pipeline/weather.py  daily weather per 0.5° point      │
                       └──────────────────────────────────────────────────────┘
                                          │
                       forecast/features.py   cell × day table, 26 features + target
                                          │
                  ┌─────────── python -m parali train ───────────┐
                  │ forecast/train.py    LightGBM + isotonic + SHAP │──► models/, eval/
                  │ forecast/report.py   eval/RESULTS.md            │
                  │ forecast/export.py   data/demo/*.parquet        │
                  └──────────────────────────────────────────────┘
                                          │
 live.py (every 3 h, FIRMS NRT) ──► data/live/          smoke/ ──► smoke_<year>.parquet
 detect/hidden.py (Sentinel-2) ──► unreported_<year>.parquet
                                          │
                     app/store.py (loads files into memory)  ◄── app/seasons.py (live or replay)
                                          │
                     app/main.py (FastAPI JSON API)  ──►  app/static/* (MapLibre dashboard)
                                          │
                     agents/bulletin.py (LangGraph)   agents/mcp_server.py (MCP tools)
```

**Three ideas to say first:**

1. Everything is a **cell × day** table. A cell is an H3 hexagon of about 36 km²; a day is one
   day of the season (15 Sep–15 Dec).
2. **No leakage:** features for day *t* use data up to *t*; the target looks at *t+1..t+3*.
3. The app never trains anything. It serves **pre-computed files** (forecast, fires, smoke,
   unreported burns), so it is fast and needs no GPU or database.

---

## 1. Settings and command line

### `config.py` (130 lines): every setting in one place

- **Paths:** `DATA_DIR`, `RAW_DIR` (downloads, overridable with `PARALI_CACHE`),
  `PROCESSED_DIR`, `DEMO_DIR`, `LIVE_DIR`, `MODELS_DIR`, `EVAL_DIR`, `SENTINEL_DIR`.
- **Study area:** `STATES`, `BBOX = (73.8, 27.6, 77.7, 32.6)`, `H3_RES = 6`.
- **Time:** `YEARS = 2019..2025`, season `SEASON_START = (9, 15)` to `SEASON_END = (12, 15)`,
  `HORIZON_DAYS = 3`, split `TRAIN_YEARS 2020-23 / VALID_YEARS 2024 / TEST_YEARS 2025`.
- **Satellites:** `SNPP_LAST_DAY` (when NOAA-20 takes over), `LIVE_SATELLITES`, `NRT_SOURCES`.
- **Sources:** FIRMS archive and area-API URLs, Open-Meteo archive and forecast URLs,
  geoBoundaries URLs (pinned to a commit so the data can't change underneath).
- **Optional LLM** for the bulletin (`PARALI_LLM_*`, `PARALI_BULLETIN_LLM`) and **MLflow** settings.
- `_load_dotenv()`: reads `.env` into the environment without overriding values already set;
  that's how `FIRMS_MAP_KEY` stays out of git.
- `season_bounds(year)`, `ensure_dirs()`.

*Why:* a reviewer can see every assumption (area, dates, split, horizon) in one file.
*Likely question:* "Why is 2019 not in training?" It only seeds the "last year" features for 2020.

### `__main__.py` (155 lines): `python -m parali <command>`

| Command | Calls | What it produces |
| --- | --- | --- |
| `data` | `pipeline.build.run` then `features.build_panel` | `data/processed/` and `panel.parquet` |
| `train` | `forecast.train.run`, `report.write`, `export.run` | `models/`, `eval/RESULTS.md`, `data/demo/` |
| `serve` | uvicorn `parali.app.main:app` | the dashboard and API |
| `live` | `live.refresh()` | `data/live/` |
| `smoke` | `smoke.model.run()` | `models/smoke/`, `eval/smoke/`, `data/demo/smoke_2025.parquet` |
| `unreported fetch / train` | `detect.hidden.fetch / train` | Sentinel-2 composites; `models/hidden_fires.*` |
| `bulletin <date>` | `agents.bulletin.generate` | `data/bulletins/<date>.json` |
| `mcp` | `agents.mcp_server.main` | MCP server over stdio |
| `drift [seasons]` | `ops.drift.run` | `eval/drift/REPORT.md` |
| `track` | `ops.tracking.backfill` | MLflow experiments |

Imports are inside each `cmd_*` function so `serve` doesn't load heavy libraries it never uses.

---

## 2. Data pipeline (`pipeline/`)

### `download.py` (70 lines)

- `get(url, params)`: HTTP GET with **exponential backoff** on network errors, 429 and 5xx
  (waits 5 s, 10 s, 20 s… and 60 s+ on rate limits), fails fast on other 4xx.
- `redact(text)`: takes the FIRMS key out of any message. The key is part of the request URL, errors
  quote URLs, and the last live error is shown publicly at `/api/live/status`.
- `split_for_forecast_api(start, end)`: Open-Meteo's forecast API refuses days more than ~3 months
  back, so older days go to its archive. Used by live weather and the Delhi smoke.
- `download(url, dest)`: streams a big file to disk once (via a `.part` file renamed at the end,
  so a crash never leaves a half file that looks complete); later calls reuse it.

### `boundaries.py` (62 lines)

- `build_districts()`: downloads geoBoundaries ADM1/ADM2, keeps districts inside Punjab and
  Haryana, returns GeoJSON. `plain()` strips diacritics ("Haryāna" → "Haryana").
- `study_area(districts)`: union of district polygons (Shapely `unary_union`).

### `grid.py` (53 lines)

- `cells_for_area(area, res)`: all H3 cells whose centre lies inside the polygons
  (`h3.polygon_to_cells`).
- `build_grid(districts)`: one row per cell (id, centre lat/lon, district, state): 2,455 cells.
- `neighbours(cell, k)`: cells exactly k rings away.

*Why H3:* equal-area hexagons; every neighbour is at the same distance; ring 1 = 6 cells.

### `firms.py` (73 lines)

- `clean(df, cells, start, end)`: the cleaning rules:
  1. inside the bounding box;
  2. drop **low-confidence** points (`confidence` starting with "l");
  3. keep **type 0** only (vegetation fire; type 2 = static industrial sources, 3 = offshore);
  4. inside the season dates;
  5. map each point to its H3 cell and keep only cells in the grid.
- `load_archive_year(year)`: downloads the India yearly archive (~330 MB total) and cleans it in
  500k-row chunks to keep memory low.
- `load_live(cells, days)`: recent fires from the area API (needs the key).

*Likely question:* "Why drop type 2?" Brick kilns and factories glow every day; they're not crop fires.

### `weather.py` (58 lines)

- `snap()` / `weather_points(grid)`: each cell is snapped to a 0.5° point, turning 2,455 cells
  into about 50 weather locations, which keeps us inside Open-Meteo's free limits.
- `fetch_season(points, year)`: daily max temperature, mean humidity, rain, max wind and dominant
  wind direction for 50 points per request, with a 5 s pause between batches.

### `build.py` (73 lines)

- `step_grid()`, `step_fires()`, `step_weather()`: each step **caches** its output
  (`data/processed/fires/<year>.parquet`, `weather/<year>.parquet`, `grid.parquet`), so a rerun
  only does missing work.
- `load_fires(years)`, `load_weather(years)`: read the cached files back.

---

## 3. Features and target (`forecast/features.py`, 236 lines): the most important file

**The trick:** each season is a **matrix** of shape (2,455 cells × ~92 days). Rolling sums and
neighbour sums become array maths instead of millions of pandas group-bys (1.2M rows in about
15 seconds).

| Function | What it does |
| --- | --- |
| `Season` (dataclass) | year, dates, `counts` (fires per cell per day), `frp` (fire intensity) |
| `season_matrix(fires, cells, year)` | builds those matrices with `np.add.at` |
| `adjacency(cells, k)` | sparse matrix A with A[i, j] = 1 if cell j is exactly k rings from i. `A @ counts` = fires in the neighbours |
| `rolling(m, window)` | sum over the last *window* days **including today**, using cumulative sums |
| `forward(m, horizon)` | sum over **t+1..t+horizon** (the target); NaN where the window runs past the season |
| `days_since(m)` | days since the last fire, capped at 30 |
| `group_rolling(m, groups)` | totals per district or state, copied back to each cell |
| `build_season(...)` | builds all features for one season |
| `build_panel(...)` | stacks all seasons; `only=year` builds just one (used by live mode) |

**The 26 features (`FEATURES`), in groups:**

- **Own cell:** `fires_1d/3d/7d/14d`, `fires_season`, `frp_3d`, `days_since_fire`.
- **Neighbours:** `ring1_1d/3d/7d` (6 adjacent cells), `ring2_3d` (next ring, ~10 km).
- **Wider:** `district_3d`, `state_3d`, `state_season_vs_last_year` (is this season ahead of last year?).
- **Memory:** `last_year_next3` (same cell, same days next week, last year), `last_year_week`,
  `last_year_season`, `history_rate` (average per season over all earlier seasons only).
- **Calendar:** `season_day`.
- **Weather (observed up to day t):** `tmax`, `rh`, `rain`, `rain_3d`, `wind`, `wind_dir_sin/cos`
  (direction as sine/cosine so 359° and 1° are close).

**Target:** `fire_next3 = forward(counts, 3) > 0`, plus `fires_next3_count` for the
"fire capture" metric. Days kept: from day 7 (a week of history) to the last day with a full
3-day window.

*Likely questions:*
- "How do you know there's no leakage?" `rolling` includes up to today; `forward` starts at
  tomorrow; `history_rate` averages earlier seasons only; a test puts fires on one date and checks
  they appear only in earlier targets.
- "Why sine/cosine for wind?" Angles wrap around; raw degrees would make 359° and 1° look far apart.

---

## 4. Training, evaluation and export (`forecast/`)

### `train.py` (168 lines)

- `PARAMS`: LightGBM, learning rate 0.02, 15 leaves, ≥1,000 rows per leaf, feature and row
  sub-sampling, L2. *Chosen on 2024 because a slower, smaller model transferred better to quieter
  seasons.*
- `BASELINES`: four simple rules the model must beat: `persistence_3d`, `neighbourhood_3d`
  (fires_3d + 0.5 × ring1_3d, the best one), `same_days_last_year`, `history_rate`.
- `split(panel)`: by season.
- `fit()`: up to 2,000 trees, **early stopping** on 2024 (100 rounds patience).
- `run(panel)`:
  1. tries **plain** vs **class-weighted** (`scale_pos_weight` = negatives/positives) and keeps
     the better on validation PR-AUC;
  2. fits **isotonic calibration** on 2024 raw scores;
  3. scores 2025 once, together with all baselines, also by state;
  4. records gain importance and a reliability table;
  5. saves `models/forecast.txt`, `calibrator.joblib` and `meta.json` (features, params, split,
     data hash, test metrics);
  6. if `PARALI_TRACKING=1`, logs to MLflow and runs the champion/challenger rule.
- `explain(booster, frame)`: `pred_contrib=True` gives exact **TreeSHAP** values per row; keeps the
  top 3 positive reasons.

*Likely question:* "Why rank by the raw score but display the calibrated one?" Isotonic creates
ties (a step function), which would scramble rankings; the raw score keeps the order.

### `metrics.py` (55 lines)

- `top_share_by_day(df, score, 0.10)`: for each day, take the top 10% of cells. Returns precision
  (share of those cells with a fire) and **fire capture** (share of all fires that fell inside them).
  Ties are broken randomly with a fixed seed, so equal scores aren't ranked in file order.
- `evaluate()`: PR-AUC, ROC-AUC, precision@10%, capture@10%, base rate, plus Brier when scores
  are probabilities.
- `reliability()`: predicted vs observed rate per probability bin.

### `report.py` (128 lines)

Writes `eval/metrics.json` and the readable `eval/RESULTS.md`: model vs baselines, by state,
calibration table, fire counts per season.

### `export.py` (109 lines)

- `write_season(booster, frame, out_dir, year, fires, previous)`: writes `forecast_<year>.parquet`
  (raw, calibrated probability, top-3 reasons with SHAP values and the feature values behind them,
  actual next-3-day count) and `fires_<year>.parquet`. Used by both training and live mode.
- `_reuse_reasons()`: with the previous build given, only rows whose score or shown values changed are
  explained again. SHAP is most of the work: a live rebuild fell from 138 to 16 seconds, with an
  identical file.
- `from_saved_model()`: re-export without retraining.

### `satellites.py` (244 lines) and `standin.py` (118 lines)

- `satellites.py`: does *adding* NOAA-20 help? Three models, same settings, only the fire data differs.
- `standin.py`: can NOAA-20 *replace* S-NPP? No training: the saved model scores 2024 and 2025 replayed as
  if S-NPP had stopped on 2 November, and with NOAA-20 all season (`eval/satellites/STANDIN.md`).

### `compare.py` (333 lines): model selection

- Seven families on identical features and splits: logistic regression and MLP (on log-scaled,
  standardised counts), random forest, HistGradientBoosting, XGBoost, LightGBM (two settings),
  and a **rank-average ensemble** (`_rank` → average percentile ranks so different score scales vote
  equally).
- `bootstrap(a, b)`: resamples whole **days** (fires cluster in time) 300 times (default) and gives a
  confidence interval for the PR-AUC difference.
- `ablation()`: retrains LightGBM with one feature group removed (own cell, neighbours, history,
  calendar, weather, district/state).
- `table()`: writes `docs/MODEL_SELECTION` numbers. Selection uses **2024 only**.

### `foundation.py` (96 lines)

Zero-shot **Chronos-Bolt** (a pre-trained time-series model): for each cell it reads last season
plus this season so far and forecasts the next 3 days. Scored exactly like LightGBM. It beats the
own-cell rule but loses to LightGBM because it can't see neighbours. Needs `torch`, so it's optional.

---

## 5. The web app (`app/`)

### `store.py` (298 lines): loads files once, answers from memory

`Store(demo_dir, year, live)` is a dataclass; every heavy attribute is a `cached_property`, so it
loads only on first use.

| Member | What it does |
| --- | --- |
| `grid`, `forecast`, `fires`, `districts` | the parquet/GeoJSON files; `forecast` gets a per-day `pct_rank` |
| `boundaries` | hexagon outlines from `h3.cell_to_boundary`, computed once |
| `dates`, `default_date()` | live: latest day; replay: the day with the most fires in the next 3 days |
| `season` | per-day totals for the timeline (fires, expected fire cells = sum of probabilities, high-risk cells ≥ 20%) |
| `risk_geojson(d, min_prob)` | GeoJSON hexagons for a day, **cached per day** |
| `fires_geojson(d, days)` | fire points |
| `top(d, n)`, `cell(cell, d)` | highest-risk cells; one cell's reasons (via `explain.describe`), 14-day history and real outcome (None = not known yet) |
| `district_summary(d)` | expected fire cells and top-10% cells per district |
| `smoke`, `smoke_day(d)` | Delhi smoke series and one day's numbers + next 3 days + season series + score |
| `unreported`, `unreported_geojson(d)` | candidate blocks and windows; each area's latest window ending ≤ the date (within 10 days); top 40 per area |

### `seasons.py` (57 lines): which season to serve

- `REPLAY = Store()`: the 2025 test season shipped with the repo.
- `live_store()`: builds a new `Store` for `data/live/` whenever `meta.json`'s `built_at` changes,
  which drops every old cache in one go.
- `get(season)`: none → live if available else replay; a year → that store, or `KeyError` (404).
- `for_date(d)`: used by the bulletin and MCP to pick the store that has that date.

### `explain.py` (46 lines)

`TEMPLATES` turns feature names into sentences ("15 fire(s) in the 6 surrounding cells over 7
days"); `describe(feature, value)` fills the value and handles "fire detected today".

### `main.py` (295 lines): FastAPI

- **Lifespan:** `_live_updates()` starts a background thread if `FIRMS_MAP_KEY` is set: every 10
  minutes it rebuilds, in a separate process, when the last build is older than 3 hours; errors are
  recorded in `LIVE_STATUS`, retried after an hour, and the last good build keeps serving.
- **Middleware:** GZip (risk map 517 KB → 77 KB); `cache_headers` sets `Cache-Control` (1 h for the
  replay or versioned live URLs, 2 min for unversioned live ones, `/api/meta` never cached). The page, styles and scripts get
  `no-cache`: browsers keep them but ask first, so a new page is never drawn with old styles.
- **Helpers:** `_season()` → 404 for unknown seasons; `_parse_day()` → 400 for bad dates, 404 for
  dates outside the season.
- **Endpoints:** `health`, `live/status`, `meta` (now with data `freshness`, `approval_enabled`,
  `research_layers`, risk `levels`, `basemap`), `risk`, `fires`, `season`, `top` (`?district=`,
  with block and villages), `cell/{cell}` (villages with coordinates, reasons in EN/HI/PA),
  `districts`, `district-list`, `district-today`, `track-record`, `villages`, `district-summary`,
  `unreported` (404 when research layers are off), `smoke`, `bulletin` (`?district=`),
  `bulletin/approve` (needs `X-Approve-Token`), `field-report` (POST a visit, GET a summary), and
  `/` (the dashboard). Every data endpoint accepts `?season=`.

### `static/` (~1,800 lines): the dashboard

- **brand/:** logo, icons and share card ([Logo and brand](BRAND.md)).
- **index.html:** header (brand, district picker, data freshness, Live/replay, EN/हिं/ਪੰ), a
  warning banner, a List/Map switch for phones, the panel (My district, Bulletin, Delhi air,
  Accuracy), the timeline bar, the map and a collapsible legend with the research layer inside.
- **style.css:** dark theme as CSS variables: lime for interface, orange for risk, cyan only for
  the research layer; self-hosted Barlow + Noto Sans Devanagari/Gurmukhi; phone layout under
  900 px; print styles for the list and the bulletin.
- **vendor/maplibre, fonts/:** MapLibre GL JS 4.7.1 and the fonts, served by the app (no CDN).
- **js/ modules:**

| File | What it does |
| --- | --- |
| `i18n.js` | every interface string in English, Hindi and Punjabi; `t()`, dates (Punjabi built by hand) |
| `api.js` | fetch helpers; `qs()` puts season, live build and district in every URL; `dayData()` caches a day and prefetches the next two |
| `map.js` | MapLibre layers: risk (faint below 10%, lighter when zoomed in), district outline, selection, fires, village dots and labels, research rings |
| `air.js` | the Delhi air tab: PM2.5, fire share range, next 3 days, SVG chart |
| `main.js` | the app: URL state, district picker, today card, "where to act" list, area details and field report, track record, bulletin and approval, WhatsApp/CSV/print, timeline, play, freshness banner, live refresh |

*Likely question:* "Why no React?" Plain ES modules and no build step are still enough: each
panel has one render function fed from one `app` state object. Preact or Svelte would be the step
if offline support and more screens arrive.

---

## 6. Live mode (`live.py`, 372 lines)

| Function | What it does |
| --- | --- |
| `current_season(today)` | the season in progress (or the last one before 15 Sep) |
| `windows(start, end, 5)` | splits the season into 5-day requests (FIRMS API maximum) |
| `fetch_fires(year, cells, today, satellite)` | downloads each window; caches windows older than a week ("settled"); asks the reprocessed feed (`_SP`) when the live one has dropped old months |
| `season_fires(year, cells, today)` | one satellite per day: S-NPP to `config.SNPP_LAST_DAY` (2 Nov 2026), NOAA-20 after |
| `fetch_weather(...)` | Open-Meteo: season so far + 3 days ahead |
| `score(frame, last_complete)` | scores days whose 3-day outcome is complete, vs the best rule |
| `refresh(today)` | the full rebuild: fires → weather → `build_panel(only=year)` → predict + calibrate → blank out unknown outcomes → `write_season` → smoke → unreported → `meta.json` |
| `refresh_in_child()` | runs `python -m parali live` as a separate process, so its memory is given back; used by the app |
| `_smoke()`, `_unreported()` | optional steps wrapped in `try`, so they never stop the forecast |
| `past_seasons()`, `keep_season()` | a finished live season is saved to `data/processed/` and becomes history for the next |
| `meta()`, `stale()`, `season_over()` | build info; older than `PARALI_LIVE_REFRESH_HOURS`? A season finished for a week is never stale |

*Key detail:* `last_complete = last_data − 3 days`; later days get `NaN` outcomes so the UI says
"not known yet" instead of a misleading 0.

---

## 7. Delhi smoke (`smoke/`)

### `data.py` (140 lines)

- `_pm_day(d)` / `fetch_pm25(start, end)`: daily mean PM2.5 from the US Embassy monitor's
  hourly files in the public OpenAQ archive (8 parallel downloads; −999 and >1,500 dropped; a
  day needs ≥16 hours); caches files older than 10 days.
- `_daily(hourly, prefix)`: hourly → daily: wind vector (u, v) from speed and direction, mean speed,
  boundary-layer mean and minimum, temperature, humidity, rain total.
- `fetch_weather(start, end, forecast)`: three points (Delhi, central Haryana, central Punjab) in one
  request; archive (ERA5) or forecast API.
- `season_weather(year)`, `season_pm25(year)`: cached per season.

### `model.py` (342 lines)

| Piece | What it does |
| --- | --- |
| `fire_points()` | each fire's distance band (near < 200 km, mid 200–350, far > 350) and `toward_delhi` = cosine between that day's wind and the direction fire → Delhi, floored at 0 |
| `daily_fire_index()` | for each day t: sum of `toward_delhi` per band over t−1..t−3, log1p |
| `weather_features()` | Delhi weather on day t + upwind winds the day before |
| `season_table()`, `build_table()` | feature table per season, joined with measured PM2.5 |
| `SmokeModel.fit()` | **backfitting**: LightGBM on weather predicts log PM2.5 minus the fire part; non-negative linear regression on fire features predicts what's left; 4 rounds |
| `SmokeModel.predict(fires=False)` | prediction with fires set to zero (the counterfactual) |
| `SmokeModel.share()` | `1 − exp(−fire term)`: the fires' share |
| `VARIANTS` | `low` (with day of season, accurate) and `high` (without it): the two ends of the share range |
| `evaluate()` | MAE (all days and 15 Oct–20 Nov), correlation, vs season average, weather only, measured yesterday and 4 days before |
| `district_shares()` | splits the fire smoke across districts by their weighted fires (both variants averaged) |
| `run()` | train 2019–23, evaluate 2024/2025, save models, export the 2025 series |
| `live()` | live season + 3 forecast days; future fires assumed equal to the last 3 days' average |

---

## 8. Satellite images (`detect/`)

### `sentinel.py` (107 lines)

- `search(bbox, start, end)`: STAC search on Element 84 Earth Search for Sentinel-2 L2A scenes
  with low cloud.
- `Grid.for_bbox()`: a fixed UTM grid so every date lines up pixel for pixel.
- `read_scene(item, grid)`: reads 6 bands from cloud-optimised GeoTIFFs with `WarpedVRT`, removes
  the +1,000 offset of newer processing baselines, masks clouds/shadows with the SCL layer.
- `nbr(img)`: normalised burn ratio.

### `geostationary*.py`: when the large fires burn (GK2A, an experiment)

| File | What it does |
| --- | --- |
| `geostationary.py` | reads the north-west corner of each GK2A image (first ~1 MB), turns it into fire power per pixel; the first five-day test |
| `geostationary_season.py` | whole seasons 2023-2025: `baseline()` (median of nearby days at the same time), the cloud rule, `evening_share()`, matches with VIIRS |
| `geostationary_check.py` | adds fires of known power to real images to test every hour; change between years |
| `geostationary_chart.py` | draws `docs/images/evening_fires.svg` |

### `hidden.py` (367 lines): possible unreported burns

| Function | What it does |
| --- | --- |
| `fetch()` | downloads every clear date for a study area at 40 m, merging the two tiles that cover it |
| `indices()` | visible brightness, NIR, NBR, MIRBI, SWIR2 |
| `new_dark()` | pixel rule: NIR fell > 0.05 to < 0.19 and visible didn't brighten (burn, not harvest) |
| `_blocks()`, `_neighbourhood()` | 10×10 pixel blocks (400 m); 3×3 block max/min |
| `pair_features()` | 29 block features per date pair; blocks usable if ≥90% clear in both |
| `area_table()` | one row per block per date pair, with VIIRS detections between the two passes (05:45 UTC) |
| `_far_from_detections()` | KD-tree: no VIIRS point within ~1.3 km |
| `fit()`, `evaluate()` | LightGBM "detected vs rest" (PU learning); leave-one-area-out AUC; thresholds |
| `train()` | trains, sets the threshold at the top-5% detected-score level, exports candidates and windows |
| `apply()`, `export()` | scores the latest windows for live mode; writes the dashboard files |

### Burn-scar experiment files (optional, need `torch`)

- `models.py`: `UNet` (4 levels) and `PrithviSeg` (Prithvi encoder + upsampling decoder using 4
  depths); `normalise()` with Prithvi's band statistics.
- `prithvi_mae.py` (866 lines): NASA/IBM's Prithvi model code **with the `timm` dependency removed**
  (local `Block`, `_Attention`, `_Mlp`; 3D patch embedding; sin/cos position embeddings; MAE encoder
  and decoder).
- `train.py`: 4 runs (U-Net, Prithvi scratch, frozen, fine-tuned), same crops and steps; loss =
  cross-entropy + Dice, no-data ignored.
- `compare.py`: bootstrap over 264 validation scenes for IoU differences.
- `punjab.py`: applies the model to a Punjab tile and checks "new scars" against VIIRS (enrichment):
  the domain-shift result.

---

## 9. Agents (`agents/`)

### `bulletin.py` (299 lines): LangGraph workflow

```
monitor  → reads district summary + fires in the last 3 days and the 3 days before
analyst  → top 5 districts; level (high if ≥10 expected fire cells or ≥20 high-risk cells,
           medium if ≥3 or ≥5); trend (rising/falling if 1.5× change); top 2 cells with reasons
writer   → English + Hindi text: template by default; optional LLM, accepted only if it passes
           consistency_problems() (no raw cell IDs, mentions the top district, trend words match,
           Hindi is ≥60% Devanagari) and unsupported_numbers() (every number is in the facts)
```

- Pydantic models (`CellNote`, `DistrictAlert`, `Text`, `Bulletin`) validate everything.
- `generate()`, `load()`, `approve()`: saved as JSON drafts; approval records name and time
  (human in the loop).

### `llm.py` (91 lines)

Minimal OpenAI-compatible client with `httpx` (no vendor SDK): `chat()` with timeout, JSON mode,
logging of latency and tokens to `data/logs/llm.jsonl`; `parse_json()` tolerates code fences.

### `mcp_server.py` (152 lines)

Eight MCP tools: `available_dates`, `get_risk`, `explain_cell`, `get_fires`, `district_summary`,
`daily_bulletin`, `delhi_smoke`, `unreported_burns`. `_store_for(d)` picks live or replay by date.

---

## 10. Operations (`ops/`)

### `drift.py` (267 lines)

- `psi(ref, cur)`: Population Stability Index with quantile bins (zero-heavy features get one zero
  bin); `ks()`: Kolmogorov–Smirnov; `level()`: stable / moderate / major.
- `check(panel, season)`: feature drift for all 26 features, prediction drift (score PSI), label
  drift, PR-AUC and lift, calibration; weekly score drift compared with **the same weeks** of the
  training seasons.
- Actions tied to impact: retrain if lift drops >25%, recalibrate if the predicted rate is off >30%.

### `tracking.py` (194 lines)

- `log_forecast()`: logs params, metrics, data hash, the LightGBM model and calibrator to MLflow.
- `promote_if_better()`: champion/challenger on **validation** PR-AUC only.
- `backfill()`: loads all recorded experiments (forecast comparison, production model, burn scars,
  smoke, unreported burns).

---

## 11. Tests (`tests/`, 87 tests)

| File | What it proves |
| --- | --- |
| `test_features.py` | rolling/forward windows, symmetric adjacency, **no future information**, neighbour counts, last-year features |
| `test_firms.py` | cleaning keeps only confident vegetation fires in area and season |
| `test_metrics.py` | fire capture counts correctly; perfect ranking scores 1 |
| `test_explain.py` | sentence templates |
| `test_api.py` | meta, risk, top, bad inputs (400/404), dashboard, bulletin, timeline, every logo file served, page and styles checked for a new release |
| `test_live.py` | 5-day windows, season switch date, live served first with replay still available, null outcomes |
| `test_live_handover.py` | NOAA-20 takes over the day after S-NPP, old months and old weather come from the archives, the key never reaches an error, no rebuild between seasons, a finished season becomes history, unchanged reasons are reused, model files keep their line ends |
| `test_live_satellites.py` | a full rebuild offline on 2025 data, with one and with two satellites |
| `test_district.py`, `test_dashboard_e2e.py` | the district view; the page in a real browser |
| `test_geostationary.py`, `test_evening.py` | GK2A fire detection and the evening-fire test |
| `test_notify.py` | daily messages |
| `test_agents.py` | bulletin workflow, approval, MCP tools, rejecting fluent-but-wrong text and invented numbers |
| `test_smoke.py` | wind alignment 1 vs 0, 3-day window, share zero without fires, API |
| `test_unreported.py` | burn vs harvest pixel rule, 400 m blocks, block features, distance to detections, API |
| `test_ops.py` | champion/challenger rule, PSI |
| `test_phase3.py` | model shapes, local attention = PyTorch reference, loss ignores no-data (skipped without torch) |
| `conftest.py` | shared fixtures; points `LIVE_DIR` at an empty temp folder so tests never depend on live data |

---

## 12. Packaging and deployment

- `pyproject.toml`: dependencies (core: numpy, pandas, h3, shapely, lightgbm, scikit-learn, FastAPI,
  LangGraph, MCP, rasterio, pystac-client, scipy) and optional groups (`dev`, `experiments`,
  `vision`, `ops`); `uv.lock` pins exact versions.
- `Dockerfile`: Python 3.11 slim, `uv sync --frozen --no-dev`, copies code, demo data, models and
  eval; writable `data/` for non-root users; runs `parali serve` on port 8000.
- `docker-compose.yml`: one service.
- `.github/workflows/ci.yml`: `uv sync --frozen`, ruff lint + format check, pytest.
- `deploy/vm/`: settings and [guide](../deploy/vm/README.md) of the public server.
- `.gitattributes`: model files keep their line ends (LightGBM on Linux cannot read CRLF).
- `deploy/huggingface/`: Space card and `deploy.sh` (copies tracked files to a Space repo).
- `.env.example`: `FIRMS_MAP_KEY`, refresh settings; `.env` is git-ignored.

---

## 13. Data files you can point at

| File | What it is |
| --- | --- |
| `data/demo/grid.parquet`, `districts.geojson` | the 2,455 cells and district outlines |
| `data/demo/forecast_2025.parquet` | every cell-day of the test season: raw, prob, reasons, outcome |
| `data/demo/fires_2025.parquet` | VIIRS points |
| `data/demo/smoke_2025.parquet` | Delhi PM2.5 measured/predicted, share range, districts |
| `data/demo/unreported_2025.parquet`, `unreported_windows_2025.parquet` | candidates and windows |
| `models/forecast.txt`, `calibrator.joblib`, `meta.json` | the production model |
| `models/smoke/`, `models/hidden_fires.*` | the smoke and unreported-burn models |
| `eval/RESULTS.md`, `metrics.json`, `model_comparison/`, `drift/`, `smoke/`, `hidden_fires/`, `burn_scars/` | every reported number |

---

## 14. Three end-to-end traces to practise out loud

**A. From raw data to the 0.266 PR-AUC**
`python -m parali data` → `build.run` (grid, fires, weather) → `features.build_panel` →
`python -m parali train` → `train.run` (plain vs weighted, early stopping on 2024, isotonic) →
scored once on 2025 → `report.write` → `export.run`.

**B. A user clicks a hexagon**
`main.js selectCell` → `GET /api/cell/{cell}?date&season` → `main.cell` → `seasons.get` →
`Store.cell` → reasons from `forecast_<year>.parquet` (computed by `train.explain` at export time)
→ `explain.describe` → JSON → details card.

**C. The live map updates**
Background thread → `live.stale()` → `live.refresh_in_child()` → `refresh()` → FIRMS in 5-day windows
(S-NPP, then NOAA-20) → Open-Meteo →
`build_panel(only=2026)` → booster + calibrator → `write_season` → smoke → unreported →
`meta.json` → `seasons.live_store()` notices the new `built_at` → browser's `refreshLive()` sees a
new version and reloads.

---

## 15. Words to be able to define

H3 · leakage · time-based split · PR-AUC · fire capture@10% · calibration (isotonic) · Brier score ·
TreeSHAP · early stopping · class weighting · bootstrap CI · ablation · PSI / KS drift ·
champion/challenger · backfitting · counterfactual share · positive-unlabeled learning ·
NBR / MIRBI · STAC / COG · masked autoencoder · LangGraph · MCP.
