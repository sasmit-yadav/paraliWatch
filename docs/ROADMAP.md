# Roadmap

| Phase | Weeks | Scope | Status |
| --- | --- | --- | --- |
| 1. Core | 1-3 | Data pipeline, forecast with baselines, calibration, SHAP, model comparison, map dashboard, tests, CI | Done |
| 2. Agents and tools | 4-5 | LangGraph bulletin agents with approval, MCP server, Chronos comparison (a scheme Q&A assistant was also built, then removed) | Done |
| 3. Vision | 6-7 | Burn-scar segmentation (Prithvi-EO-2.0 vs U-Net) | Done |
| 4. Ops + polish | 8 | MLflow tracking and registry, drift monitoring, verified Docker image, Hugging Face Space deploy | Done (Space push needs your account) |
| 5. Live and impact | 9 | Live season, smoke reaching Delhi, possible unreported burns from Sentinel-2 | Done |

## Phase 1 follow-ups

- [x] Live mode: pull today's fires with a FIRMS key and forecast the current season ([Live mode](LIVE.md))
- [ ] Weather forecast (next 3 days) as features, not only observed weather
- [ ] Geostationary fire detections to reduce the satellite-timing blind spot
- [ ] Separate forecasts for day +1, +2, +3
- [ ] Conformal intervals on each cell's probability
- [x] Deploy demo mode to Hugging Face Spaces (script ready: `deploy/huggingface/deploy.sh`)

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
