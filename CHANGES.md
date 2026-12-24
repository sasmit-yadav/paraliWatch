# Changes: district-first dashboard

Branch `district-first-fixes`. Built after an outside product review found the model strong but the
dashboard unusable for its intended user: a district officer could not pick their district, the
"highest risk" list could not say where to go, and the header showed ML metrics. Everything below
is about one question: *where should I act today in my district?*

Tests: 54 (49 run by default; the rest need optional model groups or `PARALI_E2E=1` for the browser test); `ruff` clean.

## For officials (the dashboard)

| Before | Now |
| --- | --- |
| One region-wide map; no way to choose a district | District picker in the header, remembered per browser and kept in the link. "All districts" shows a region overview with the districts to watch |
| "Highest risk today: Tarn Taran, Punjab" ×7 | "Where to act first": each area named by **block and its largest villages** ("Khadur Sahib block: Khadur Sahib, Bharowal, Khawaspur +4 more") |
| PR-AUC and "fires caught in top 10% of cells" in the header | "Today in [district]": high-risk areas, areas likely to see a fire in the next 3 days, fires in the last 3 days with the trend. Model metrics moved to an **Accuracy** tab |
| "45% chance", "128.8 cells expected", blank map below 5% | Plain levels (High 35%+, Medium 20–35%, Low 10–20%, Very low 5–10%) that match the legend, whole numbers, "areas" not "cells". 5–10% now drawn faintly |
| Selected cell showed an H3 id and coordinates | Selected area shows block, tehsil, all villages (also labelled on the map) and a **Directions** link |
| No proof it works locally | **Track record**: "In the last 7 days with known outcomes, 50 of 70 areas flagged here had a fire within 3 days" |
| No way to report back | **Field report** on each area: burning now / already burned / harvested, not burned / ploughed / standing crop / nothing found |
| Nothing to forward | **Copy for WhatsApp** (counts, named areas, map links), **Download list** (CSV), **Print** for the list and the bulletin |
| English only (Hindi only inside the bulletin) | Whole interface, model reasons and bulletin in **English, Hindi and Punjabi**; fonts for Devanagari and Gurmukhi included |
| No warning when live data was old | **Freshness banner**: data hours old, last refresh failed, or season over |
| Map squeezed above a long list on phones | Phone layout: list first, map behind a List / Map switch, legend collapsed, larger tap targets |
| Unreported-burn rings on by default, amber on orange | Under "Research layers", off by default, with a warning that they are places to check, not evidence; cyan rings; can be switched off server-wide |
| Legend covered the map; 11 px grey hints failed contrast | Collapsible legend; small text raised to 12 px and lightened to pass WCAG AA |

## Bulletin

- **One bulletin per district** (`/api/bulletin?district=`) naming the blocks and villages to act on
  first, plus the regional bulletin as before.
- **Punjabi** added to English and Hindi, in the template and the LLM path.
- The check against invented numbers now runs on **every language** (it only checked English, so a
  Hindi bulletin could carry made-up figures). The script check ignores place names, which stay in
  Latin script.
- **Approval needs a shared code** (`PARALI_APPROVE_TOKEN`, sent as `X-Approve-Token`). Without it
  set, approval is switched off. Anyone could approve as anyone before.
- An approved bulletin is **flagged when newer data arrives** after approval.
- The dashboard, the WhatsApp text and the bulletin quote the **same expected number** (one
  half-up rounding on the server; a test guards it).

## API

New: `/api/district-list`, `/api/district-today` (district or region), `/api/track-record`,
`/api/villages`, `POST|GET /api/field-report`.
Changed: `/api/top?district=` (each area with `level`, `block`, `tehsil`, `villages`),
`/api/cell/{cell}` (`village_points`, reasons in `text_i18n` for en/hi/pa), `/api/meta`
(`freshness`, `approval_enabled`, `research_layers`, `levels`, `basemap`), `/api/bulletin?district=`
(`pa`, `data_changed_since_approval`), `/api/bulletin/approve` (token), `/api/unreported` (404 when
research layers are off). The MCP `daily_bulletin` tool takes a district too.

## Data

- `parali/pipeline/places.py` joins Punjab and Haryana village boundaries (Census 2011 codes, LGD
  block names; MIT licence, pinned commit) to the H3 grid: 19,363 villages in 2,448 of 2,455 areas
  → `data/demo/places.parquet` (0.7 MB). Census tags like "(237)", "(Part)", "(MC + OG)" and
  serial numbers in block names are removed.
- Live mode caches settled weather days instead of refetching the whole season every 3 hours.

## Settings (`.env`, all optional)

| Setting | Effect |
| --- | --- |
| `PARALI_APPROVE_TOKEN` | Code needed to approve bulletins. Unset: approval off |
| `PARALI_FIELD_TOKEN` | Code needed to send field reports. Unset: open (demo) |
| `PARALI_RESEARCH_LAYERS=0` | Hide possible unreported burns (the Hugging Face deploy sets this) |
| `PARALI_TILES`, `PARALI_TILES_ATTRIBUTION` | Basemap tiles. OpenStreetMap's own server is for demos only |

## Engineering

- Frontend split into ES modules: `js/i18n.js`, `api.js`, `map.js`, `air.js`, `main.js` (no build
  step). The old `app.js` is gone.
- MapLibre and fonts are served by the app (`static/vendor/`, `static/fonts/`): no unpkg or Google
  Fonts at run time.
- Loading and error states with a Retry button.
- New tests: `tests/test_district.py` (13) and `tests/test_dashboard_e2e.py` (Playwright: loads, picks
  a district, opens an area, switches to Punjabi, reloads from the URL, no script errors). CI runs
  the browser test in its own job.
- Docs updated: README, `docs/ROADMAP.md`, `docs/DEVLOG.md`, `docs/CODE_GUIDE.md`, `docs/DATA.md`,
  `.env.example`, Hugging Face deploy notes.
- Removed from the shared archive (not from git): `.env`, `_to_delete/`, caches, `data/index`
  (old assistant index), `data/ops/feedback.db`.

## Second round: the open items

| Item | Result |
| --- | --- |
| NOAA-20 detections | Downloaded 2019-2025 archives (FIRMS `viirs-jpss1`). Same target, unseen 2025: PR-AUC 0.266 → 0.280, top-10% capture 36.8% → 38.5%, day-bootstrap 95% CI +0.010 to +0.018. Experiment only; production unchanged (live needs the NOAA-20 NRT feed). `eval/satellites/RESULTS.md` |
| Wheat season (1 Apr - 31 May) | Wheat model trained (2020-23), validated 2024, tested 2025: PR-AUC 0.527 vs 0.461 for the best rule; the paddy model transfers as it is (0.530). In 2025, wheat-season detections were 3.4x the paddy season's. Model in `models/wheat/`. `eval/wheat/RESULTS.md` |
| Daily push | `python -m parali notify` (and `PARALI_NOTIFY_AT` inside the dashboard): Telegram and email per subscriber, district bulletin in their language with the 5 riskiest areas and map links. Approved bulletins only by default. Needs your bot token or SMTP login |
| Hindi/Punjabi village names | Not possible from public data: the LGD web service has local names for almost no Punjab or Haryana villages |
| Harvest progress (Sentinel-2) | Not done: reachable, but a multi-hour full-region pull. Plan in `docs/ROADMAP.md` |

| Model benchmark | LambdaRank, CatBoost and random forest on one and two satellites, chosen on 2024: LightGBM on two satellites wins (2025 PR-AUC 0.280); other algorithms within ~0.004. Gains come from data, not model swaps. `eval/challengers/RESULTS.md` |
| NOAA-20 in live mode | `PARALI_SATELLITES=snpp,noaa20` pulls the NOAA-20 NRT feed and scores with `models/noaa20/` (2025 PR-AUC 0.414 vs rule 0.340 on its two-satellite target). Tested end to end offline |
| User guide | `docs/USER_GUIDE.md`: who it is for, every screen and option, field reports, bulletins, morning messages, admin settings. All docs indexed in `docs/README.md` |

Tests: 60 (55 run by default).

## Third round: 24 December 2026

| Item | Result |
| --- | --- |
| Evening fires (GK2A, 2023-2025) | Large fires now burn after the daytime VIIRS passes: 76% of afternoon large-fire pixels came after 15:00 in 2023, 99% in 2024 and 2025. They add nothing to the forecast, so production is unchanged. `eval/geostationary/SEASON.md`, `eval/evening/RESULTS.md` |
| Logo | Header, icons, share card, print, docs. `docs/BRAND.md` |
| Live data | Stuck at 2 Nov 2026 because S-NPP was switched off. NOAA-20 takes over; replayed on 2025 with no loss. The 2026 season is complete: PR-AUC 0.324 vs 0.231 for the rule. `docs/LIVE.md`, `eval/satellites/STANDIN.md` |
| Public site | Shows the live season instead of only the 2025 replay, and rebuilds by itself during a season once the NASA key is on the server. `deploy/vm/README.md` |
| Fixed | Old styles with a new page; the FIRMS key in public error messages; model files broken by Windows line ends; field reports lost on every deploy; Delhi smoke failing late in the season; black margins in print |

Tests: 87 (82 run by default).

## Not done here (needs new data or real users)

- Harvest progress as a model feature (Sentinel-2): a multi-hour data pull on a proper machine.
- Serving the wheat season in the dashboard.
- WhatsApp Business delivery (needs a Meta business account and an approved template).
- Hindi and Punjabi spellings of village names (no public source has them).
- Using field reports in evaluation: the storage and form are in place; the reports themselves
  must come from field teams.
