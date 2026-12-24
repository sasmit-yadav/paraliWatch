# Roadmap

| Phase | Weeks | Scope | Status |
| --- | --- | --- | --- |
| 1. Core | 1-3 | Data pipeline, forecast with baselines, calibration, SHAP, model comparison, map dashboard, tests, CI | Done |
| 2. Agents and tools | 4-5 | LangGraph bulletin agents with approval, MCP server, Chronos comparison (a scheme Q&A assistant was also built, then removed) | Done |
| 3. Vision | 6-7 | Burn-scar segmentation (Prithvi-EO-2.0 vs U-Net) | Done |
| 4. Ops + polish | 8 | MLflow tracking and registry, drift monitoring, verified Docker image, Hugging Face Space deploy | Done (Space push needs your account) |
| 5. Live and impact | 9 | Live season, smoke reaching Delhi, possible unreported burns from Sentinel-2 | Done |

## District-first dashboard (done, after the product review)

- [x] District picker (remembered, in the URL); today's numbers per district; region overview lists districts to watch
- [x] Village, block and tehsil names for every area (Census 2011 / LGD village boundaries, `parali/pipeline/places.py`)
- [x] Plain risk levels (High / Medium / Low / Very low) matching the legend; "areas", not "cells"; whole numbers
- [x] Track record per district and region-wide; model metrics moved to an Accuracy tab
- [x] Per-district bulletins in English, Hindi and Punjabi; invented-number check on every language
- [x] Bulletin approval needs a shared code; approved bulletins flagged when the data changed after approval
- [x] Field reports ("what the team found") stored per area: the feedback loop and future labels
- [x] Live data freshness banner (stale, failed refresh, season over)
- [x] Copy for WhatsApp, CSV download, print views; date, district, area and language kept in the URL
- [x] Hindi and Punjabi interface; self-hosted MapLibre and fonts (Devanagari, Gurmukhi)
- [x] Phone layout (list first, map behind a switch); contrast and keyboard fixes; collapsible legend
- [x] Unreported burns moved behind a "Research layers" toggle (off by default, switch-off for public servers)
- [x] Live weather cache: past days are not refetched on every rebuild
- [x] Browser smoke test (Playwright) in CI
- [ ] Wire field reports into evaluation (precision of unreported burns, district hit rates)
- [x] Push delivery: daily message per district by Telegram and email (`parali/ops/notify.py`); WhatsApp Business still open (needs a Meta business account)
- [ ] Hindi and Punjabi place names: checked the LGD web service; local-script village names are almost all empty for Punjab and Haryana (3 of ~770 in a sample)

## Model follow-ups from the review

- [ ] Harvest progress as a feature (Sentinel-2 harvested vs standing paddy): likely the largest gain. Sentinel-2 is reachable; a full-region, multi-season pull is a multi-hour job. Plan: COG overviews (~160 m) of B04/B08/B12 per H3 cell every 5 days, 2024-2025 first
- [x] NOAA-20 experiment ([results](../eval/satellites/RESULTS.md)): PR-AUC 0.266 -> 0.280 on 2025 for the same target, day-bootstrap 95% CI +0.010 to +0.018. Not yet in production: live mode needs the NOAA-20 NRT feed. NOAA-21 has no yearly archive yet
- [x] Wheat season experiment ([results](../eval/wheat/RESULTS.md)): 2025 wheat-season detections were 3.4x the paddy season's; wheat model PR-AUC 0.527, paddy model as-is 0.530, best rule 0.461. Model saved in `models/wheat/`; dashboard support still open

- [x] Benchmark of LambdaRank, CatBoost and random forest on one and two satellites ([results](../eval/challengers/RESULTS.md)): LightGBM on two satellites chosen on 2024
- [x] Live mode can use S-NPP + NOAA-20 (`PARALI_SATELLITES=snpp,noaa20`), up to 2 Nov 2026
- [x] S-NPP was switched off on 2 Nov 2026: NOAA-20 takes over in live mode ([replayed on 2024 and 2025](../eval/satellites/STANDIN.md))
- [ ] Alert when the newest satellite day stops moving during a season
- [ ] Before September 2027: retrain with 2025 (and 2026) added, and check calibration, which ran low in 2026
- [ ] NOAA-20 + NOAA-21 as the two-satellite model, once NOAA-21 has seasons to train and test on
- [ ] Serve the wheat season in the dashboard (the model is in `models/wheat/`)

## Phase 1 follow-ups

- [x] Live mode: pull today's fires with a FIRMS key and forecast the current season ([Live mode](LIVE.md))
- [ ] Weather forecast (next 3 days) as features, not only observed weather
- [x] Geostationary fire detections (GK2A, 2023-2025): large fires now burn after the daytime VIIRS passes ([results](../eval/geostationary/SEASON.md)). Not in live mode
- [ ] Evening-fire layer in live mode, using the simple rule ([why not the model](../eval/evening/RESULTS.md)); first check how late live GK2A images arrive
- [ ] Separate forecasts for day +1, +2, +3
- [ ] Conformal intervals on each cell's probability
- [x] Deploy demo mode to Hugging Face Spaces (script ready: `deploy/huggingface/deploy.sh`)

- [x] Live mode on the public site ([server guide](../deploy/vm/README.md)); needs the NASA key on the server before 15 Sep 2027
- [ ] Dashboard about 1024 px wide (tablets): the timeline text runs ~60 px past the edge

## Phase 3 follow-ups

- [ ] Label 200-300 Punjab fields (burned / harvested / standing) and fine-tune the burn-scar model on them
- [x] Two-date (change) input; flag burns VIIRS misses ([Unreported burns](HIDDEN_FIRES.md), as places to check)
- [ ] Field labels (burned / ploughed / unchanged) to measure the candidates' precision and correct VIIRS counts
- [ ] More study areas, or the whole of both states at lower cost (fewer bands, 60 m)

## Phase 4 follow-ups

- [ ] Weekly drift job during the season (GitHub Actions cron) that posts when an action is needed
- [ ] Score champion and challenger side by side on a live season (A/B test)

## Smoke follow-ups

- [ ] More PM2.5 monitors (CPCB stations via the OpenAQ API with a key) for a city average
- [ ] Use the fire forecast's expected fires for the forecast days instead of carrying the last 3 days forward
