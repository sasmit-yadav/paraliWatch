<p align="center"><img src="../parali/app/static/brand/logo.svg" alt="Parali Watch: crop-residue fire risk, Punjab and Haryana" width="560"></p>

# Documentation

| Document | Read it for |
| --- | --- |
| [User guide](USER_GUIDE.md) | Who the dashboard is for, every screen and option, field reports, bulletins, morning messages, admin settings |
| [Interview guide](INTERVIEW_GUIDE.md) | The pitch, the demo, numbers to remember, the questions interviewers ask, the December 2026 stories |
| [Learning guide](LEARNING_GUIDE.md) | Every AI concept used, in plain words, with the file that implements it |
| [Code guide](CODE_GUIDE.md) | Every source file explained |
| [Architecture](ARCHITECTURE.md) | Packages, API endpoints, design choices |
| [Data](DATA.md) | Sources, licences, what each is used for |
| [Model selection](MODEL_SELECTION.md) | Model families, bootstrap tests, calibration, NOAA-20, wheat season, challengers |
| [Live mode](LIVE.md) | Forecasting the current season; which satellite, what happens between seasons |
| [Agents and MCP](AGENTS_AND_MCP.md) | Bulletins (EN/HI/PA, per district, checks), MCP in plain words and setup |
| [Server guide](../deploy/vm/README.md) | Running the public site: setup, deploy, going back, the NASA key, backup, what to check when something is wrong |
| [Logo and brand](BRAND.md) | Every logo file, what it is for, colours, rules when changing it |
| [Operations](OPS.md) | MLflow, drift, field reports, access control, daily push, Docker, deployment |
| [Smoke](SMOKE.md) | How much of Delhi's PM2.5 the fires add |
| [Unreported burns](HIDDEN_FIRES.md) | Sentinel-2 burns the fire satellite missed (research layer) |
| [Burn scars](BURN_SCARS.md) | Prithvi-EO-2.0 vs U-Net segmentation |
| [Roadmap](ROADMAP.md) | What is done and what is open |
| [Development log](DEVLOG.md) | Decisions and findings, newest first |
| [Changes, December 2026](../CHANGES.md) | Everything changed after the product review |

Results: [`eval/RESULTS.md`](../eval/RESULTS.md) (forecast), [`eval/satellites/`](../eval/satellites/RESULTS.md)
(NOAA-20 added), [`eval/satellites/STANDIN.md`](../eval/satellites/STANDIN.md) (NOAA-20 instead of S-NPP),
[`eval/geostationary/`](../eval/geostationary/SEASON.md) (evening fires, GK2A), [`eval/evening/`](../eval/evening/RESULTS.md) (evening fires in the forecast),
[`eval/wheat/`](../eval/wheat/RESULTS.md) (wheat season),
[`eval/challengers/`](../eval/challengers/RESULTS.md) (LambdaRank, CatBoost, random forest).
