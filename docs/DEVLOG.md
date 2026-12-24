# Development log

Decisions and findings, newest first. Each entry says what changed and why.


## Logo, and two bugs only the live site showed

- **Logo.** Redrawn as SVG from the picture and put in the header, tab icon, home-screen icons, share card,
  printed pages and docs ([files and colours](BRAND.md)). Printed pages lost their black margins.
- **Huge logo for returning visitors.** Their browsers drew the new page with the saved old stylesheet,
  so the images fell back to their drawing size (1,800 px). A clean browser did not show it. The page,
  styles and scripts now carry `no-cache`, and the images their real size.
- **Model unreadable on the server.** `git archive` on Windows rewrote the model's line ends as CRLF;
  LightGBM on Linux stops at "Model format error". The site served precomputed files, so only a trial
  rebuild on the server showed it. `models/**/*.txt` is now `-text` in `.gitattributes`.
- **Field reports and deploys.** Reports lived inside the container and were lost with it. Data folders
  are now mounted from the server's disk.

## Live data after S-NPP

- **What was wrong.** The live season had stopped at 2 November 2026 without an error. NOAA switched
  S-NPP off that day, and FIRMS keeps answering its feed with a header and no rows.
- **NOAA-20 takes over** from 3 November, one satellite per day. Replayed on 2024 and 2025 with the saved
  model, this costs nothing (2025: 0.266 either way). The two-satellite model is not used after that
  date, because it needs both.
- **The whole 2026 season** is now scored: PR-AUC 0.324 against 0.231 for the best rule.
- **Old weather.** Open-Meteo's forecast API refuses days more than about three months back, which broke the
  Delhi smoke rebuild late in the season. Older days now come from its archive.
- **Key in errors.** FIRMS puts the key in the URL, and the last live error is public at
  `/api/live/status`. The key is now removed from every message.
- **Small server.** Rebuilds run in their own process, reuse unchanged explanations (138 s to 16 s on
  a laptop) and stop between seasons, so the public site can run live mode.

## Evening fires (GK2A)

- **Timing.** Of the large-fire pixels GK2A saw between 12:00 and 18:00, 76% came after 15:00 in 2023
  and 99% in 2024 and 2025, after the daytime VIIRS passes. The fall in VIIRS counts is therefore not
  an equal fall in burning.
- **A control that did its job.** The first run showed "fires" on days without burning: cloud edges.
  They were colder than the ground around them, so pixels more than 1 K colder are dropped. The rule
  was chosen on the 2025 control days and used unchanged on 2023 and 2024.
- **Forecast.** Evening fires add nothing to the VIIRS forecast (0.280 both ways). For large evening
  fires, a simple rule (last 3 days, cell and neighbours) beats a model trained on one season
  (PR-AUC 0.328 vs 0.212). The live model is unchanged.

## Model benchmark, two satellites live, user guide

- **Benchmark.** LambdaRank, CatBoost and random forest, each on one and two satellites, chosen on
  2024. LightGBM on two satellites wins validation (0.374) and scores 0.280 on 2025; CatBoost and
  random forest land within 0.004 on 2025. LambdaRank ranks within a day, so pooled PR-AUC does
  not apply; on fires caught in the top 10% it trails (35.1% vs 36.8%). The lesson: the second
  satellite moved the score by +0.014; swapping algorithms moved it by noise.
- **Two satellites in live mode.** `PARALI_SATELLITES=snpp,noaa20` pulls `VIIRS_NOAA20_NRT` too
  and scores with `models/noaa20/` (trained on both, isotonic-calibrated on 2024; 2025 PR-AUC
  0.414 vs its rule 0.340). Smoke and unreported burns keep S-NPP. An offline end-to-end test runs
  the full rebuild on 2025 data in both modes.
- **User guide** (`docs/USER_GUIDE.md`) for officials and administrators, and `docs/README.md` as
  the index of every document.

## Second satellite, second season, daily push

- **NOAA-20.** Its yearly FIRMS archive is published as `viirs-jpss1`. With S-NPP + NOAA-20
  detections as features and the same S-NPP target, the 2025 PR-AUC goes from 0.266 to 0.280
  (resampling days: +0.010 to +0.018, positive in every resample); fires caught in the top 10%
  from 36.8% to 38.5%. The production model is unchanged for now: live mode would also need the
  NOAA-20 NRT feed, and the live season would have to be rebuilt with a FIRMS key.
- **Wheat season.** S-NPP detections in 1 Apr - 31 May stayed at 13-19k a year while paddy-season
  detections fell from 84k (2021) to 5k (2025): in 2025 the wheat season had 3.4x the paddy
  season's fires. Same features and settings: the wheat model scores PR-AUC 0.527 on 2025, the
  paddy model applied as it is 0.530, the best rule 0.461. Weather came from NASA POWER because
  the Open-Meteo archive refused requests from the build machine.
- **Village names in Hindi and Punjabi.** The LGD web service answers, but local-script village
  names are empty for almost all Punjab and Haryana villages, so names stay in Latin script.
- **Daily push.** `parali notify` sends each subscriber their district's bulletin (their language,
  the five riskiest areas with map links, a dashboard link) by Telegram and email. Only approved
  bulletins go out unless PARALI_NOTIFY_DRAFTS=1.

## District-first dashboard (after an outside product review)

The review's verdict: a strong model inside a dashboard built for ML reviewers. An officer could
not pick their district, the riskiest list read "Tarn Taran, Punjab" seven times with no way to
tell the rows apart, and the header showed PR-AUC. This pass rebuilt the dashboard around "where
should I act today in my district?":

- **Places.** Every forecast area now has a block, a tehsil and its villages, from Census/LGD
  village boundaries (19,363 villages; 7 of 2,455 areas have none). Census tags such as "(237)"
  and "(Part)" are stripped; serial numbers in block names ("Khadur-Sahib-10") too.
- **Levels match the legend.** High is 35%+ (on the live 2026 season those areas burned 46% of the
  time), Medium 20-35% (27%), Low 10-20%. An earlier draft used 20% for High and produced "50
  high-risk areas, about 18 fires expected", which reads as a contradiction.
- **Track record over metrics.** For Tarn Taran in the week to 22 Oct 2026, 50 of the 70 areas in
  its daily top 10 had a fire within 3 days. That sentence builds more trust than a PR-AUC.
- **Bulletins per district, in Punjabi too.** The number check now reads every language (it only
  read English before), and the script check ignores place names, which stay in Latin script.
- **Safety.** Approval needs a shared code (it was open to anyone); approved bulletins are flagged
  when newer data arrives; unreported burns sit behind a research toggle that public servers
  switch off.
- **Field reports** start the feedback loop the project never had: they are the labels the
  unreported-burns model needs and the evidence of use a deployment needs.

## 2026-10-26 (later): removed the scheme assistant; added Delhi smoke and unreported burns

**Removed.** The scheme Q&A assistant (retrieval, reranker, GraphRAG, voice input, LoRA and DPO
experiments, LLM judge, answer tracing and feedback) worked and was evaluated, but answered a
question the dashboard's users (officers deciding where to send teams) rarely ask, and cost a
1 GB model download and slow first answers. The bulletin keeps its optional LLM writer and its
number check. Everything is in the git history.

**Delhi smoke** (`parali/smoke`, [Smoke](SMOKE.md)).
- Data: measured PM2.5 from the US Embassy monitor via the public OpenAQ archive (no key; 84-92 of
  92 days per season); hourly wind at 100 m and boundary-layer height from Open-Meteo.
- First try: one LightGBM with fire counts as features, monotone constraints included. Worse than
  weather alone on 2024 and 2025, because VIIRS counts fell ~10x and trees can't extrapolate.
- Final: LightGBM for weather + a non-negative log-linear term for wind-weighted fires, fitted by
  backfitting. 2025 MAE 32.6 vs 33.2 weather only vs 34.7 season average; smoky weeks 46.7 vs 49.5.
- The fires' share is a counterfactual (fires set to zero) and shown as a low-high range (7-13%,
  smoky weeks 10-21%) because day of season and burning are confounded.

**Possible unreported burns** (`parali/detect/hidden.py`, [Unreported burns](HIDDEN_FIRES.md)).
- Sentinel-2 at 40 m for three 0.5-degree study areas, every clear date of Oct-Nov 2025.
- Pixel-level matching with VIIRS had failed before (1.1x). At 400 m blocks (VIIRS's accuracy) the
  share of newly dark pixels alone gives AUC 0.82: the scale of the features must match the
  labels.
- Positive-unlabeled LightGBM, leave-one-area-out AUC 0.79-0.86; it helps most where the simple
  rule is weak (Kaithal 0.66 -> 0.79).
- Elkan-Noto correction tried for a count of missed fires: c = 0.004, implying VIIRS sees under 1%
  of burns. Rejected. A visual audit showed some candidates may be ploughed fields, so the product
  shows "places to check", top 40 per area, never "hidden fires".
- The disk filled up mid-run (scene composites); intermediate tables are no longer written to
  disk, only candidates.

**Also:** MCP has `delhi_smoke` and `unreported_burns`; live rebuilds refresh both, each failing
soft; MLflow backfill logs the two new experiments instead of the removed ones.

## 2026-10-26: live 2026 season

- The dashboard only replayed 2025, a finished season. Live mode now runs the same saved model on
  this season's data: NASA FIRMS near-real-time VIIRS S-NPP fire points (same sensor as training)
  and Open-Meteo forecast weather, through the same `build_panel` code. Rebuild: ~2 minutes on 2
  cores; refreshed every 3 hours in the background.
- FIRMS area API accepts at most 5 days per request, so the season is fetched in 5-day windows;
  windows older than a week are cached because near-real-time files stop changing.
- Outcomes are only complete 3 days after a forecast, so the last 3 days show "not known yet"
  instead of a misleading 0, and only completed days are scored.
- 2026 so far (31 scored days to 22 Oct): PR-AUC 0.227 vs 0.144 for the best simple rule,
  capture@10% 72.6% vs 54.7%. Not comparable with the 2025 table (partial, concentrated season);
  the comparable part is the margin over the rule, which held.
- API: every data endpoint takes `?season=`; the bulletin agents and MCP tools pick the season by
  date. Dashboard: Live / replay switch, data-freshness badge, build-versioned URLs so caches
  never serve an old build, a check for new builds every 10 minutes.
- The key lives only in `.env` (git-ignored) or a Space secret; `data/live/` is git-ignored.

## 2026-10-25 (evening): speed

- Warm-up at start-up is now on by default and also precomputes (and saves) the vectors of every
  sentence in the index: later starts are ready in ~9 s, and no question waits for a model load.
- Quote picking 0.7-1.2 s -> 0.07 s (sentence vectors reused).
- Reranker capped at 320 tokens per pair: same recall@1 (0.95), worst case 8.5 s -> 2.5 s.
  256 tokens and smaller rerank pools were faster but lost accuracy, so they were rejected.
- Repeated questions answered from a cache in milliseconds; map data gzip-compressed (517 -> 77
  KB per day), cache headers, and the next two days prefetched in the browser.
- `/api/assistant/status` reports "ready" only after warm-up has finished.

## 2026-10-25 (later): dashboard redesign and final polish

- New dark "control room" design (inspired by NVIDIA's product pages: black, one lime accent,
  bold condensed type). Interface accent and data colours are kept apart: the risk ramp is one
  orange hue, validated as an ordinal palette on the dark map.
- Added a season timeline (`/api/season`) with play/pause, hover tooltips and arrow-key
  stepping; tabs for Risk / Bulletin / Assistant; headline metrics in the header; example
  questions; answers shown as cited statements. Checked in a headless browser at desktop and
  phone sizes: play, keys, timeline click and hover, and the assistant all work, no console errors.
- Quote answers no longer include letter boilerplate (recipients, e-mail lines, signatures) and
  very long clauses are cut at commas: median length 162 -> 150 words, same gold-page citation
  (87%) and key-fact recall (79% with graph, 68% without). The LLM and judge results in
  `eval/rag` and `eval/judge` were produced before this change; their LLM-written answers are
  unaffected.

## 2026-10-25: Phase 4, operations, evaluation with a judge, preference tuning, deployment

**Docker, verified for the first time**
- Built and ran the image: dashboard, forecast API and cited answers work (1.4 GB).
- Docker Hub rate-limited the base image pull: the base image is now a build argument.
- Running as a non-root user (as Hugging Face Spaces do) failed: libraries cache models under
  `HOME`, which was `/`. Set `HOME`, `HF_HOME` and the model cache inside a writable `/app/data`;
  re-tested as user 1000 with warm-up, first answer in 9 s.

**MLflow**
- Backfilled 30 runs into 5 experiments; the production LightGBM model is registered as
  `parali-forecast` with alias `champion`; loaded back, predictions are identical.
- Champion/challenger on the validation season only (unit-tested).

**Drift**
- PSI per feature: 14 of 26 features drifted majorly in 2025 (season fire counts down >80%),
  score PSI 0.62. Yet lift 5.4x (validation 4.1x) and predicted fire rate within 10%: the action
  is "investigate the data source", not retrain.
- First version compared each week with the whole training season and flagged the normal rise
  of the season as drift; now each week is compared with the same weeks of past seasons. Then
  2024 week 1 reads 0.08 (stable) and 2025 week 1 already 0.83: an early warning before any
  outcome is known.

**Tracing and feedback**
- OpenTelemetry-style spans for every answer; the reranker is the slow step (~5 s on 2 cores).
- The first down-voted answer in testing exposed quotes cut at "w.e.f."; abbreviations no longer
  end a sentence; quote-mode fact recall without the graph 64% -> 68%.

**CI, reproduced locally before it ever runs on GitHub**
- CI runs `ruff check`, `ruff format --check` and pytest in the locked environment. The code had
  never been formatted: formatted the whole code base and fixed the lint findings (the vendored
  Prithvi file is exempt).
- A fresh clone with `uv sync --frozen` on Python 3.11 failed 3 feature tests: the lock resolves
  pandas 3.1 there (the local Python 3.10 environment had pandas 2.3), and pandas 3 returns
  object arrays from `.map()`, which numpy refuses as indices. Made the indices explicit integers.
- Reproducibility under the locked Python 3.11 environment: the rebuilt feature table is
  identical (max difference 0.0 over 1.2M rows x 28 columns); retraining gives test PR-AUC 0.267
  vs 0.266 and fire capture 36.7% vs 36.8% (scikit-learn 1.9 vs 1.7; tree count 214 vs 263).
  The committed model was kept.

**Lesson (again): one heavy job at a time.** A container test running next to the judge model
pushed the machine out of memory and killed the judge mid-run; it was re-run afterwards.

## 2026-10-24 (evening): Phase 3, burn-scar segmentation, voice input, LoRA

**Burn scars**
- First tried weak labels for Punjab (dNBR near VIIRS points). Fires were only ~1.1x more likely
  than random pixels to sit on a large dNBR drop: harvest, haze and VIIRS's 375 m pixel swamp the
  signal. Dropped it rather than train on noise; switched to NASA's labelled HLS Burn Scars set.
- Vendored Prithvi-EO-2.0 model code and removed its `timm` dependency (it pulled a torchvision
  that broke on CPU torch). Proved the local block is identical: unit test vs PyTorch attention, and
  masked-reconstruction loss 0.043 with official weights vs 0.83 random.
- Four runs, same data/steps/seed, no checkpoint picking on validation: fine-tuned Prithvi 0.758
  IoU, Prithvi from scratch 0.706, U-Net 0.700, frozen encoder 0.627. Paired bootstrap: +0.05 to
  +0.06 over both baselines, CI above zero. Pre-training, not architecture, is what helped.
- On Sentinel-2 over Tarn Taran it flags 81-96% of post-harvest cropland as burned: domain shift.
  Short-interval "new scar" check gives only 1.15-1.25x enrichment with VIIRS. Not shown on the
  dashboard; local labels are the next step.
- Memory lesson: 2 CPUs / ~6 GB for all jobs. Running the LLM server beside the reranker or
  training got processes OOM-killed; heavy jobs now run strictly one at a time.

**Voice**
- `/api/transcribe` (faster-whisper, int8 CPU) and a mic button; answers are read aloud with the
  browser's own speech synthesis, so no TTS model or licence is needed (MMS-TTS is non-commercial).
- PyAV 17+ breaks faster-whisper 1.2's decoder; pinned `av<17`.
- FLEURS Hindi, 100 utterances: tiny WER 1.06 (Latin script, loops), base 1.04 (mostly Urdu
  script), small 0.57 / CER 0.26. Chose small.

**LoRA fine-tune of Qwen2.5-0.5B**
- Prompting failed: base 0.5B cited sources in 0/37 answers (1.5B: 1/37).
- Synthetic data: doc2query on 23 held-out chunks -> 114 questions -> 68 kept by the retrieval
  round-trip filter -> grounded quote targets + 12 reranker-verified "not found" negatives.
- First model repeated sentences: overlapping chunks had put duplicate sentences in 14 of 80
  targets. Fixed `_extractive` de-duplication (also in the live assistant) and rebuilt the data.
- OOM twice: full-vocabulary logits (~2 GB at 3,300 tokens) -> loss on answer positions only
  (verified identical); quadratic attention memory -> cap 2,304 tokens.
- Result: 19/37 answers pass guardrails (0 missing citations), but fact recall 0.61 vs 0.79 for
  plain quotes and too many Hindi refusals. Not the default; teacher quality is the limit.
- LLM refusals are now recorded as `llm_declined` instead of being counted as guardrail failures
  (the helpline number in the "not found" text was tripping the number check).

## 2026-10-24 (later): Phase 2, assistant, agents, MCP, foundation model

**Documents**
- Government sites (agriharyana, agriwelfare, CAQM, CREAMS) block automated downloads and web
  search is disabled for this account, so the corpus was collected by hand: 7 CAQM directions and
  advisories, 2 PIB releases, the Haryana Mera Pani Meri Virasat note, 4 ICAR-CREAMS bulletins.
  Two off-topic PDFs ("residue" in refineries and tea pesticides) were excluded.
- Five CAQM notices were scans (two with no text). Added Tesseract OCR with text sidecars.
- Printed web pages repeat a header and footer on every page: removed, and the footer URL became the
  citation link. Chart pages in the bulletins were mostly axis numbers: filtered.
- The project author supplied a summary of Haryana measures (incentives, subsidies, penalties) with
  no source. It is in the corpus labelled UNVERIFIED in every citation; the assistant is told to say
  so and to show both figures where it conflicts with official text (Mera Pani Meri Virasat:
  Rs 7,000 in the official 2020-21 note, Rs 8,000 in the summary).

**Retrieval** (50-question set; details in docs/RAG.md)
- Reranking with multilingual bge-reranker-v2-m3: recall@1 0.61 -> 0.95. An English reranker
  dropped Hindi recall@1 to 0.10.
- Fixed 180-word chunks beat structure-aware and semantic chunking on these OCR'd documents.
- MiniLM embeddings beat the 4x larger mpnet.
- Reranker latency ~6 s on 2 cores with 20 candidates; 10 candidates keep recall@1 at 0.95 (2.8 s).
- BM25 gave zero scores on a tiny test corpus (IDF of a word in half the documents is 0): switched
  to BM25+.

**Generation**
- A local Qwen2.5-1.5B answered fluently but without citations in 36 of 37 cases; rejected drafts
  swapped two states' figures and changed dates. Kept quote mode as the default.
- The local LLM server was killed by the memory limit when it ran next to the reranker; evaluation
  now retrieves and generates in separate stages.
- Grammar-constrained JSON on the local server took ~5 minutes per call; graph extraction now parses
  free-form output instead.
- Bulletins: the small model passed the schema and number checks yet contradicted the trend and
  produced broken Hindi. Added consistency checks and made the template the default.

- Quote-mode answers were walls of OCR text (legal sentences of 80+ words). Long sentences are now
  split at clause breaks and the 5 closest clauses are quoted: fact recall 59% -> 64%, citations on
  a correct page 84% -> 87%. A reviewed knowledge graph adds related facts: 64% -> 79% (optimistic;
  see docs/RAG.md).
- File transfers between the build machine and the repo folder reused staging paths and silently
  wrote stale copies of three files; caught by checksums, fixed, and every transferred file verified.

**Forecast**
- Chronos-Bolt (small, zero-shot) beat the own-cell rule but lost to LightGBM by 0.068 PR-AUC
  (bootstrap CI above zero): it can't see neighbouring cells.

## 2026-10-24: Phase 1 core (data, forecast, dashboard)

**Data**
- Used FIRMS yearly **country archives** (VIIRS S-NPP, India) instead of the area API for past
  seasons: they need no key and cover full years. Live mode will use the API with a key.
- geoBoundaries names carry diacritics ("Haryāna"); names are normalised to ASCII before matching.
- Open-Meteo returned HTTP 429 when we requested 175 points at 0.25 degrees for 7 seasons. Moved to
  a 0.5 degree point grid (53 points), longer backoff on 429, and a pause between batches. All 7
  seasons then downloaded in about 2.5 minutes.
- Found that VIIRS daytime detections fell ~17x from 2021 to 2025 while night detections roughly
  doubled. Documented in `docs/DATA.md` as a limitation: the model predicts satellite-detected fires.

**Features**
- Each season is held as a cells x days matrix; neighbour sums are sparse-matrix products. Building
  1.2 M rows takes ~15 s.
- Tests check that no feature on day *t* sees fires from day *t+1* onward.

**Model**
- First LightGBM (lr 0.05, 63 leaves) stopped at 25 trees: it fit the high-fire 2020-2021 seasons
  and did not transfer to 2024. Slower and smaller settings (lr 0.02, 15 leaves, 1,000 rows per
  leaf) improved validation PR-AUC from 0.341 to 0.351.
- Class weighting beat plain training on validation (0.3507 vs 0.3452); kept.
- Compared 7 model families plus an ensemble. All learned models are within bootstrap noise of
  each other; all beat the best rule clearly. Kept LightGBM for speed and exact SHAP. Full write-up:
  `docs/MODEL_SELECTION.md`.
- Isotonic calibration beat Platt scaling on cross-fitted 2024 data; ranking stays on raw scores
  because isotonic creates ties.
- Test season 2025: PR-AUC 0.266 (best rule 0.191, random 0.049); the top 10% of cells each day
  held 36.8% of the next 3 days' fires (best rule 33.6%).

**Dashboard**
- First basemap (CARTO raster) showed an "API key required" watermark; switched to OpenStreetMap
  tiles, desaturated so the risk colours stand out.
- Cells under 5% chance are left clear; the first version coloured almost the whole map.
- "Top 1%" replaces "riskier than 100% of cells", which read badly.
