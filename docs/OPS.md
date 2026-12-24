# Running it for real: tracking, drift, live data, deployment (Phase 4)

A model that scores well once is not a product. This page covers what keeps Parali Watch
trustworthy after it ships, and how to deploy it. Each section answers four questions:
**what is it, why does it matter here, how is it built, and what did we find.**

| Part | Command / endpoint | Code |
| --- | --- | --- |
| Experiment tracking + model registry | `python -m parali track`, `PARALI_TRACKING=1 python -m parali train` | `parali/ops/tracking.py` |
| Drift monitoring | `python -m parali drift [season ...]` | `parali/ops/drift.py` |
| Live refresh + online scoring | background thread in the app; `python -m parali live` | `parali/live.py` |
| Container | `docker compose up` | `Dockerfile` |
| Public site (parali.sasmit.me) | [server guide](../deploy/vm/README.md) | `deploy/vm/` |
| Public demo | `bash deploy/huggingface/deploy.sh <user>/<space>` | `deploy/huggingface/` |

Install the optional tracking dependency with `uv sync --group ops` (MLflow). Everything else
runs on the core install.

---

## 1. Experiment tracking and the model registry (MLflow)

**What.** Experiment tracking records every training run: settings (parameters), results
(metrics), and outputs (artifacts such as the model file), in one searchable place. A *model
registry* keeps numbered versions of a model and labels (aliases) such as `champion` that say
which version is live.

**Why here.** The project already has 30+ experiments spread over JSON files: seven forecast
model families, bootstrap tests, four burn-scar models, the smoke model, the unreported-burn
model. Without
a tracker the only record of "why is this the production model?" is a document. With one, every
number can be traced to the run that produced it, and retraining can't silently replace a better
model with a worse one.

**How.**

- Storage is local: a SQLite database and an artifact folder under `data/ops/` (not committed).
  Browse it with `mlflow ui --backend-store-uri sqlite:///data/ops/mlflow.db`.
- `python -m parali track` (backfill) loads everything already in `eval/` into five experiments:
  `forecast-model-comparison` (16 runs), `forecast-production`, `burn-scars` (4 runs with loss
  curves), `delhi-smoke` (2 seasons), `unreported-burns` (3 held-out areas). It refuses to run
  twice unless `--force`.
- `PARALI_TRACKING=1 python -m parali train` logs a new training run with its data hash,
  registers the LightGBM model (MLflow's LightGBM format, so `mlflow.lightgbm.load_model` and
  serving tools work) and stores the calibrator and metadata alongside.
- **Champion/challenger rule** (`promote_if_better`): a new version gets the `champion` alias
  only if its PR-AUC on the *validation* season beats the current champion. The test season is
  never used to choose. A rejected version is tagged `challenger-rejected`, so the attempt stays
  visible. Unit-tested with three versions (better, worse, better).

**Checked.** The registered champion, loaded back through MLflow, gives exactly the same
predictions as the model file (maximum difference 0.0 on 1,000 rows).

---

## 2. Drift monitoring

**What.** *Drift* means the data a model sees after deployment no longer looks like its training
data. Three kinds matter:

- **Feature (input) drift.** The inputs change, for example fewer fires detected per cell.
- **Prediction drift.** The model's output scores change. This needs no labels, so it can be
  watched every day of a live season.
- **Label / performance drift.** The outcome rate changes, or the model ranks worse. This can
  only be seen once outcomes are known.

**How it is measured.**

- **PSI (Population Stability Index).** Cut the training values of a feature into 10 quantile
  bins, then compare the share of new values in each bin:
  `PSI = sum((new% - train%) * ln(new% / train%))`.
  The usual reading, from credit scoring: below 0.10 stable, 0.10 to 0.25 moderate, above 0.25
  major. Fire counts are mostly zero, so identical bin edges are merged and zero gets one bin
  instead of ten (unit-tested on zero-heavy data).
- **KS statistic.** The largest gap between the two cumulative distributions, as a second opinion.
- **Weekly score drift is compared with the same weeks of the training seasons.** Comparing
  October with "the whole training season" would flag the normal rise of the burning season as
  drift.
- **Calibration.** Mean predicted probability against the actual fire rate.

**Actions are tied to impact, not to drift alone.** A drift alarm that never leads to a decision
gets ignored.

- **Retrain** if lift (PR-AUC divided by the fire rate) falls more than 25% below its value on the
  validation season.
- **Recalibrate** if the predicted fire rate is off by more than 30%.
- **Investigate** if inputs moved but neither of the above happened.

**What we found** (`eval/drift/REPORT.md`).

| Season | Fire rate (train -> season) | Score PSI | Features with major drift | Lift (validation 4.1x) | Predicted / actual fire rate | Action |
| --- | --- | --- | --- | --- | --- | --- |
| 2024 | 0.184 -> 0.086 | 0.18 moderate | 9 of 26 | 4.1x | 1.00* | investigate |
| 2025 | 0.184 -> 0.049 | 0.62 major | 14 of 26 | 5.4x | 1.10 | investigate |

\*2024 is the season the calibrator was fitted on, so 1.00 is by construction.

- The inputs drifted massively. Season-level fire counts fell by more than 80% (for example
  `state_3d`, fires in the state over the last 3 days: mean 1,156 -> 96). This is the satellite
  detection drop already documented in Phase 1. Only the weather features and the day of the
  season stayed stable.
- **Yet the model still ranks well (lift 5.4x) and its probabilities are within 10% of reality.**
  Every fire feature fell together, so the *relative* order of cells held, and the fire rate fell
  with the scores. So the right call is "investigate the data source", not "retrain".
  Retraining on drift alone would have been wasted work.
- **Early warning.** In 2025 the weekly score PSI was already 0.83 in the first week of the
  season (2024: 0.08), weeks before the outcome data shows anything. That is the signal that
  would have prompted checking the satellite data at the start of the season.

---

## 3. Tracing and the feedback loop (removed with the assistant)

Earlier versions traced every answer of the document assistant (OpenTelemetry-style spans per
step) and turned thumbs-down ratings into new evaluation cases; that loop found and fixed a
sentence-splitting bug. Both were tied to the assistant and were removed with it; they remain in
the git history. The ideas carry over: the live season's online scoring (section 8) is this
project's feedback loop now, with real outcomes instead of ratings.

---

## 4. Field reports, access control and the daily push (December 2026)

- **Field reports** (`parali/ops/field.py`, `POST /api/field-report`): after a visit, a team
  records what it found in an area: burning, already burned, harvested, ploughed, standing crop,
  nothing. This is the feedback loop the project lacked: real labels for the unreported-burns
  model (burned vs ploughed) and evidence of use. SQLite at `data/ops/field_reports.db`.
  `PARALI_FIELD_TOKEN` restricts who can report.
- **Access control.** Approving a bulletin needs `PARALI_APPROVE_TOKEN`; without it approval is
  switched off. `PARALI_RESEARCH_LAYERS=0` hides possible unreported burns (the Hugging Face deploy
  sets it), because ploughed fields look like burns and the layer could be read as accusations.
- **Data freshness.** `/api/meta` reports how old the live data is and whether the last refresh
  failed; the dashboard shows a banner. Previously a failed refresh was invisible to users.
- **Daily push** (`parali/ops/notify.py`): Telegram and email per subscriber; approved bulletins
  only unless `PARALI_NOTIFY_DRAFTS=1`. Configuration in the [user guide](USER_GUIDE.md).
- **Browser test in CI.** `tests/test_dashboard_e2e.py` (Playwright) loads the dashboard, picks a
  district, opens an area, switches to Punjabi and reloads from the URL; a second CI job runs it.

---

## 5. Docker

`docker compose up` builds and runs the app on port 8000.

**Verified in Phase 4.** The image builds (1.4 GB, CPU-only). In the running container
`/api/health`, the forecast endpoints and the dashboard answer.

Changes made while verifying:

- The base image is a build argument (`--build-arg BASE_IMAGE=...`), useful when Docker Hub
  rate-limits.
- Experiment-only weights (the burn-scar model) stay out of the build context.
- The container must work as a non-root user, as on Hugging Face Spaces. Running it with
  `-u 1000` once exposed a real bug: downloads failed with "Permission denied" because libraries
  write caches under `HOME`, which was `/`. The image sets `HOME` inside a writable `/app/data`
  and creates `data/live`, `data/raw` and `data/bulletins` writable for any user.

---

## 6. Public demo on Hugging Face Spaces

A free CPU Space (2 vCPU, 16 GB) runs the full app.

1. Create a Space at https://huggingface.co/new-space with SDK **Docker** and hardware
   **CPU basic**.
2. `pip install -U huggingface_hub && huggingface-cli login` (a token with *write* access).
3. From the repository root: `bash deploy/huggingface/deploy.sh <your-username>/<space-name>`.

The script copies only git-tracked files and uses `deploy/huggingface/README.md` as the Space
card, which tells Hugging Face to use port 8000. It leaves out the 25 MB burn-scar weights, which
the app doesn't use (Spaces need Git LFS above 10 MB). It was tested against a local git remote. The real push needs
your Hugging Face login.

For live mode on the Space, add the secret `FIRMS_MAP_KEY` (never commit it). Live mode also
needs the archive of earlier seasons, which the repository does not ship; without it the Space
reports the reason at `/api/live/status` and keeps serving the 2025 replay. See
[Live mode](LIVE.md).

To let an LLM write the bulletin on the Space, set the Space secrets `PARALI_LLM_BASE_URL`,
`PARALI_LLM_MODEL`, `PARALI_LLM_API_KEY` and `PARALI_BULLETIN_LLM=1`. The bulletin's checks
(numbers must come from the facts, Hindi must be Devanagari, ...) still apply.

---

## 7. Speed

Measured on a 2-core cloud machine (a normal laptop is faster).

| What | Before | After | How |
| --- | --- | --- | --- |
| One day's risk map download | 517 KB | 77 KB | GZip compression |
| Stepping / playing through the season | a request per day | instant | The browser keeps day data and fetches the next two days ahead; responses carry cache headers |
| Second request for the same day's map | rebuilt each time | from memory | The 2,455-hexagon GeoJSON is built once per day and cached |

(The assistant's speed work, such as a capped reranker and cached sentence vectors, went with
the assistant.)

## 8. Live data

Live mode ([details](LIVE.md)) is the operational loop the rest of this document prepares for:

- **Scheduled refresh:** a background thread in the app checks every 10 minutes and rebuilds the
  live season when the last build is older than `PARALI_LIVE_REFRESH_HOURS` (3). A failed
  rebuild (network, NASA outage) is logged, shown at `/api/live/status` without the key, and retried
  after an hour; the last good build keeps being served. Between seasons nothing is rebuilt.
- **A feed can end without an error.** FIRMS answered with no rows after S-NPP was switched off on
  2 November 2026, and the live season stood still. The date to watch is `last_data_date`, not the
  state. Nothing alerts on it yet.
- **Online evaluation:** each rebuild scores the days whose outcome is complete against the best
  simple rule. This is the live version of the offline test, and the number to watch for drift:
  if the model ever falls behind the rule for a sustained period, retraining is due.
- **Cache safety:** live responses carry the build time in their URL, so browsers never show an
  old build as new.
- **Optional parts fail soft:** the Delhi smoke update and the Sentinel-2 unreported-burn check
  run inside the same rebuild, each in its own `try`. If OpenAQ, Open-Meteo or the Sentinel-2
  archive is down, the fire forecast still updates and the dashboard keeps the previous smoke and
  burn layers.

## 9. What is not done (and would be next)

- **Alerts.** Drift and latency are reports, not notifications. Next would be a scheduled job
  (cron or GitHub Actions) running `python -m parali drift` weekly during the season and posting
  to a channel when an action other than "none" appears.
- **An alert when `last_data_date` stops moving** during a season (see section 8).
- **A backup of field reports** from the server; today it is a manual copy.
- **A/B testing.** The champion/challenger rule compares models offline. Comparing them on a live
  season would need both scored side by side on the same days.
