<p align="center"><img src="parali/app/static/brand/logo.svg" alt="Parali Watch: crop-residue fire risk, Punjab and Haryana" width="760"></p>

# paraliWatch

**Parali Watch forecasts where crop-residue (paddy straw) fires are likely in Punjab and Haryana
over the next 3 days, explains why, and shows it on a map**, so officials can send teams and
machines before the burning, not after. It also estimates **how much of Delhi's PM2.5 the fires
add** and what the next 3 days look like, flags **fields that look freshly burned on Sentinel-2
where the fire satellite saw nothing**, writes a daily bulletin for district officers in English
and Hindi, and exposes all of this as tools for AI assistants through an MCP server.

**Live demo:** <https://parali.sasmit.me> (the 2026 season, with the 2025 test season as a replay).

![Dashboard: today in Sangrur district, where to act first, and the fire-risk map](docs/images/dashboard.png)

## Why

Every October and November, paddy-straw burning in Punjab and Haryana adds heavy smoke to north
India's air. Satellites count fires after they happen. Parali Watch turns those counts into a
forward-looking, explained risk map at ~36 km2 resolution.

## Results (unseen 2025 season)

| Method | PR-AUC | Fire capture @10% |
| --- | --- | --- |
| **Parali Watch (LightGBM)** | **0.266** | **36.8%** |
| Best simple rule (fires in and around the cell, last 3 days) | 0.191 | 33.6% |
| Random guess | 0.049 | 10.0% |

*Fire capture @10%: if officials watched only the 10% of cells ranked highest each day, the share
of the next 3 days' fires they would cover.*

**Live 2026 season:** the same model, not retrained, ran on this season's satellite data and scored
itself as outcomes came in. Over the whole season (82 days to 12 Dec) it beat the best simple rule:
PR-AUC 0.324 vs 0.231, and 44.0% vs 37.6% of fires caught in the top 10% of areas. The satellite it
learned from was switched off mid-season; NOAA-20 took over without a loss. Seasons differ in how much
burns, so compare each with its own rule, not with 2025; see [Live mode](docs/LIVE.md). Full results:
[`eval/RESULTS.md`](eval/RESULTS.md).
How the model was chosen (7 model families, bootstrap tests, ablation):
[`docs/MODEL_SELECTION.md`](docs/MODEL_SELECTION.md).

**Second satellite and second season (experiments):** adding NOAA-20 detections lifts the 2025
PR-AUC from 0.266 to 0.280 for the same target ([results](eval/satellites/RESULTS.md)). For the
wheat-residue season (1 Apr - 31 May), where 2025 saw 3.4x as many detected fires as the paddy
season, a wheat model scores 0.527 against 0.461 for the best simple rule, and the paddy model
transfers as it is (0.530) ([results](eval/wheat/RESULTS.md)).

**When the large fires burn (2023-2025, experiment):** the daytime VIIRS passes come at about
12:50-14:30. A geostationary satellite (GK2A) that looks every 10 minutes shows that large fires moved
past them: **76%** of its large-fire pixels between 12:00 and 18:00 came after 15:00 in 2023, and
**99%** in 2024 and 2025. In the same years VIIRS daytime detections fell by 86%, so that fall cannot
be read as an equal fall in burning. See [Evening fires](eval/geostationary/SEASON.md). Adding these
fires to the forecast does not improve it, but a simple rule on them finds 72% of the next large
evening fires in the top 10% of cells, against 41% for the forecast ([results](eval/evening/RESULTS.md)).

![Large-fire pixels by hour in 2023, 2024 and 2025](docs/images/evening_fires.svg)

**Smoke reaching Delhi (2025 test):** weather plus upwind fires predicts Delhi's daily PM2.5 with
an average error of 32.6 µg/m³ (weather alone 33.2, season average 34.7; smoky weeks 46.7 vs
49.5). Crop fires added an estimated **7-13%** of Delhi's PM2.5 over the season and **10-21%** in
the smoky weeks. See [Smoke](docs/SMOKE.md).

**Possible unreported burns:** in three study areas, a model trained only on VIIRS-confirmed burns
ranks Sentinel-2 blocks with AUC 0.79-0.86 in areas it never saw, and flags 4.8 burn-like blocks
with no fire detected nearby for every detected one. Shown as places to check, because ploughed
fields can look similar. See [Unreported burns](docs/HIDDEN_FIRES.md).

## What's inside

Using the dashboard (who it is for, every screen and option, field reports, bulletins, morning
messages): [user guide](docs/USER_GUIDE.md). New to the project? Start with the [learning guide](docs/LEARNING_GUIDE.md): every AI concept
used here, in plain words, with the file that implements it and the result it produced. To explain
the code file by file, use the [code guide](docs/CODE_GUIDE.md); for interviews, the
[interview guide](docs/INTERVIEW_GUIDE.md).

| Part | What it does | Details |
| --- | --- | --- |
| Forecast | LightGBM risk per ~36 km2 cell for the next 3 days, calibrated, with SHAP reasons | [Model selection](docs/MODEL_SELECTION.md) |
| Live mode | Today's risk map for the current season from NASA's near-real-time fire data, rebuilt every 3 hours and scored as the season goes; 2025 kept as the replay | [Live mode](docs/LIVE.md) |
| Smoke reaching Delhi | Delhi PM2.5 from weather + wind-weighted upwind fires (LightGBM + non-negative fire term, backfitting); fires' share by counterfactual, as a low-high range; next 3 days; source districts | [Smoke](docs/SMOKE.md) |
| Possible unreported burns | Sentinel-2 change features per 400 m block; positive-unlabeled learning with VIIRS as free labels; leave-one-area-out evaluation and a visual audit | [Unreported burns](docs/HIDDEN_FIRES.md) |
| Dashboard | Dark control-room map: season timeline with play, cell explanations, top-risk list, Delhi air and bulletin tabs, unreported-burn layer | [Architecture, dashboard design](docs/ARCHITECTURE.md) |
| Bulletin agents | LangGraph monitor -> analyst -> writer; EN + HI; official approves | [Agents and MCP](docs/AGENTS_AND_MCP.md) |
| MCP server | 8 tools: dates, risk, explanations, fires, district summary, bulletin, Delhi smoke, unreported burns | [Agents and MCP](docs/AGENTS_AND_MCP.md) |
| Foundation models | Chronos-Bolt zero-shot vs the tuned forecast; Prithvi-EO-2.0 (NASA/IBM) fine-tuned for burn scars (0.758 vs 0.700 IoU for a U-Net), Punjab transfer tested honestly | [Model selection, section 10](docs/MODEL_SELECTION.md), [Burn scars](docs/BURN_SCARS.md) |
| Operations | MLflow tracking + model registry (champion/challenger), drift monitoring, live scoring | [Operations](docs/OPS.md) |
| Deployment | Verified Docker image; one-command Hugging Face Space deploy | [Operations, sections 5-6](docs/OPS.md) |

## Quick start

Needs Python 3.10+ and [uv](https://docs.astral.sh/uv/). The repository ships the trained model
and 2025 demo data, so the dashboard runs without downloading anything.

```bash
git clone https://github.com/sasmit-yadav/paraliWatch.git
cd paraliWatch
uv sync
uv run python -m parali serve
```

Open http://127.0.0.1:8000 (API docs at http://127.0.0.1:8000/docs).

Optional: **live mode** (the current season, from today's satellite data). Get a free key at
https://firms.modaps.eosdis.nasa.gov/api/map_key/, then:

```bash
cp .env.example .env            # put the key in FIRMS_MAP_KEY=; git ignores .env
uv run python -m parali data    # once: the archive of earlier seasons the features need
uv run python -m parali serve   # builds the live season in the background (~2 min)
```

A **Live / replay** switch then appears in the header, and each rebuild also refreshes Delhi's
smoke outlook and the unreported-burn check from the newest Sentinel-2 images. Details:
[Live mode](docs/LIVE.md).

Other commands:

```bash
uv run python -m parali bulletin 2025-11-07
uv run python -m parali notify --dry-run                # daily district bulletins by Telegram / email
uv run python -m parali.forecast.satellites            # NOAA-20 experiment (downloads ~340 MB)
uv run python -m parali.forecast.standin               # NOAA-20 in place of S-NPP, replayed on 2024 and 2025
uv run python -m parali.forecast.wheat                 # wheat-season model (downloads ~330 MB)
uv run python -m parali.forecast.challengers           # LambdaRank, CatBoost, random forest vs LightGBM
uv run python -m parali mcp                            # MCP server over stdio
uv run python -m parali smoke                          # train + evaluate the Delhi smoke model
uv run python -m parali unreported fetch --year 2025   # Sentinel-2 images of the study areas (~25 min)
uv run python -m parali unreported train               # train + evaluate the unreported-burn model
```

Or with Docker: `docker compose up --build`. How the public site is run, updated and rolled back:
[server guide](deploy/vm/README.md).

**Running it for real officials** (all optional, in `.env`; see `.env.example`):

| Setting | What it does |
| --- | --- |
| `PARALI_APPROVE_TOKEN` | Shared code needed to approve a bulletin. Unset = approval switched off |
| `PARALI_FIELD_TOKEN` | Shared code needed to send field reports. Unset = open (demo) |
| `PARALI_RESEARCH_LAYERS=0` | Hides "possible unreported burns" (do this on anything public) |
| `PARALI_TILES` | Basemap tile URL. OpenStreetMap's own server is for demos only |

### Phase 3 extra (optional)

```bash
uv sync --group vision           # burn-scar models: python -m parali.detect.train / compare / punjab
```

See [Burn scars](docs/BURN_SCARS.md) for data downloads and exact commands.

### Operations (Phase 4)

```bash
uv run python -m parali drift 2024 2025       # drift report -> eval/drift/REPORT.md
uv sync --group ops && uv run python -m parali track   # load all experiments into MLflow
uv run mlflow ui --backend-store-uri sqlite:///data/ops/mlflow.db
PARALI_TRACKING=1 uv run python -m parali train        # log + register a new model (champion only if better)
bash deploy/huggingface/deploy.sh <hf-user>/<space>   # public demo (see docs/OPS.md)
```

### Rebuild everything from the raw data

```bash
uv run python -m parali data    # downloads ~330 MB of FIRMS archives, boundaries, weather (~5 min)
uv run python -m parali train   # trains, evaluates, writes eval/ and data/demo/ (~2 min)
uv run python -m parali.pipeline.places   # village/block/tehsil names per area -> data/demo/places.parquet
uv run pytest                   # 87 tests (model tests skip unless the optional groups are installed)
```

## How it works

1. **Data:** NASA FIRMS VIIRS fire points (2019-2025), Open-Meteo ERA5 weather, geoBoundaries
   districts. See [`docs/DATA.md`](docs/DATA.md).
2. **Grid:** 2,455 H3 hexagons (~36 km2) covering both states.
3. **Features:** 26 per cell per day: recent fires in the cell and around it, last year's fires on
   the same days, past-season history, day of season, weather. Only data available by that day.
4. **Model:** LightGBM, trained on 2020-2023, tuned and calibrated on 2024, tested once on 2025.
5. **Explanations:** the top 3 SHAP reasons per cell, written as plain sentences ("15 fires in the
   6 surrounding cells over 7 days").
6. **Dashboard:** FastAPI + MapLibre, built around one question: *where should I act today in my
   district?* Pick a district (remembered, and kept in the link) to get today's numbers (high-risk
   areas, areas likely to see a fire, fires in the last 3 days and the trend), the riskiest areas
   named by **block and villages**, a track record ("of the 10 areas flagged here each day last
   week, 50 of 70 burned"), and a list to copy into WhatsApp, download as CSV or print. Click an
   area for its villages, directions, the reasons, its 14-day history, what actually happened, and
   a one-tap field report. The interface is in English, Hindi and Punjabi, works on a phone (list
   first, map behind a switch), and warns when live data is stale or a refresh failed.
7. **Smoke:** Delhi's measured PM2.5 (US Embassy monitor, OpenAQ archive) modelled from the
   weather and the fires upwind in the 3 days before; the fires' share is what disappears when the
   fires are set to zero.
8. **Unreported burns:** Sentinel-2 images of three study areas every 2-5 days; blocks that
   changed like VIIRS-confirmed burns, with no VIIRS fire nearby.

Architecture: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Honest limitations

- It predicts **satellite-detected** fires. Detected daytime fires fell ~17x from 2021 to 2025, but
  since 2024 nearly all the large fires GK2A sees come after the daytime passes
  ([Evening fires](eval/geostationary/SEASON.md)). How much total burning changed is not known.
- The 2025 test season was much quieter than the training seasons.
- Weather adds little because training used observed weather; live mode uses forecast weather
  for the coming days, a small mismatch.
- Live mode does not learn from the current season; it is scored on it. In 2026 the probabilities ran
  a little low: of the areas given 20-35%, 35% had a fire.
- Delhi smoke: weather explains most of the day-to-day change; the fires' share is a range, not a
  measurement, and peaks are under-predicted. One monitor, not a city average.
- Unreported burns: no ground truth. Ploughed fields can look like burned ones at 40 m, so the
  candidates are places to check, not a count of missed fires. Three study areas only.
- The Prithvi burn-scar model is accurate on NASA's US data but does not transfer to post-harvest
  Punjab without local labels; it is documented, not shown on the map.

## Roadmap

Done: phase 1 (data, forecast, model comparison, dashboard), phase 2 (bulletin agents, MCP
server, foundation-model comparison), phase 3 (burn-scar segmentation), phase 4 (tracking,
registry, drift, deployment), live mode, Delhi smoke and unreported burns. A scheme Q&A assistant
(retrieval, voice input, fine-tuned small LLMs) was built and later removed because officers in
this workflow rarely need it; it stays in the git history. Open follow-ups are in [`docs/ROADMAP.md`](docs/ROADMAP.md); decisions and
findings in the [development log](docs/DEVLOG.md).

## Data credits

NASA FIRMS (VIIRS S-NPP) · Open-Meteo / Copernicus ERA5 · geoBoundaries · village, block and
tehsil boundaries from [datta07/INDIAN-SHAPEFILES](https://github.com/datta07/INDIAN-SHAPEFILES)
(MIT; Census 2011 / LGD codes) · MapLibre GL JS (BSD-3) · Barlow and Noto Sans fonts (OFL) · OpenStreetMap
contributors (basemap) · OpenAQ and the US Embassy New Delhi air-quality monitor · NASA/IBM
Prithvi-EO-2.0 and HLS Burn Scars · Copernicus Sentinel-2 (Element 84 Earth Search on AWS).

## Licence

MIT. See [LICENSE](LICENSE).
