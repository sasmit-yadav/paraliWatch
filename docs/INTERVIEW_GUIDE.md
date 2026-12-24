# Interview guide: explaining Parali Watch

How to present this project in an interview, what to say about each design decision, and answers
to the questions interviewers usually ask. Every number here comes from `eval/` and can be shown
live.

File-by-file explanation of the code: [CODE_GUIDE.md](CODE_GUIDE.md).

## 1. The 30-second pitch

> Every October and November, farmers in Punjab and Haryana burn paddy straw, and the smoke reaches
> Delhi. Satellites only count fires after they happen. I built Parali Watch, which forecasts which
> ~36 km2 areas are likely to see fires in the next 3 days and explains why, so officials can act
> before the burning. On the unseen 2025 season, the 10% of areas it ranks highest each day contain
> about 37% of the fires that follow, and it beats every simple rule I tested, including
> "fire spreads where fire already is". I compared seven model families, checked the differences
> with a bootstrap test, and documented a data problem I found: daytime fire detections fell 17x
> since 2021 while night detections doubled. It runs live on the current season, estimates how
> much of Delhi's PM2.5 the fires add, and flags fields that look freshly burned on Sentinel-2
> where the fire satellite saw nothing.

## 2. The 2-minute walkthrough

Say it in this order. Each step has one decision worth defending.

1. **Problem framing.** Binary classification: for each cell and day, "will at least one fire be
   detected here in the next 3 days?". *Decision:* a 3-day window because officials need lead
   time, and 1-day targets are very noisy.
2. **Data.** NASA FIRMS VIIRS fire points 2019-2025 (309k points in the area), ERA5 weather from
   Open-Meteo, district boundaries from geoBoundaries. *Decision:* yearly archives, no API key.
3. **Grid.** 2,455 H3 hexagons at resolution 6. *Decision:* hexagons have equal area and every
   neighbour is the same distance away, unlike square grids or villages of very different sizes.
4. **Features.** 26 per cell-day: the cell's recent fires, its neighbours' fires, last year's fires
   on the same days, past-season history, day of season, weather. *Decision:* every feature uses
   only data available by the end of that day (no leakage), checked by a unit test.
5. **Split.** Train 2020-2023, validate 2024, test 2025. *Decision:* split by season, never by
   random rows.
6. **Model.** LightGBM with class weighting, isotonic calibration. *Decision:* chosen on validation
   after comparing 7 families; all learned models were statistically tied, LightGBM won on speed and
   exact SHAP explanations.
7. **Output.** A map with each cell's probability, rank and top 3 reasons in plain language.

## 3. Numbers to remember

| What | Value |
| --- | --- |
| Area | Punjab + Haryana, 43 districts, 2,455 H3 cells (~36 km2 each) |
| Training rows | 805k cell-days (2020-2023); 1.2M rows overall |
| Test season fire rate | 4.9% of cell-days (random PR-AUC = 0.049) |
| Model PR-AUC on 2025 | **0.266** |
| Best simple rule PR-AUC on 2025 | 0.191 |
| Fire capture @10% on 2025 | **36.8%** (best rule 33.6%, random 10%) |
| ROC-AUC on 2025 | 0.849 |
| Brier score | 0.074 raw -> 0.041 calibrated |
| Model vs best rule (bootstrap, 2024) | +0.112 PR-AUC, 95% CI +0.067 to +0.157 |
| Fires detected per season | 84,206 (2021) -> 5,215 (2025) |
| Night share of detections | 0.2% (2021) -> 8.1% (2025) |
| Live 2026, whole season (82 scored days to 12 Dec) | PR-AUC 0.324 vs best rule 0.231; capture@10% 44.0% vs 37.6% |
| S-NPP switched off 2 Nov 2026, NOAA-20 instead (replayed on 2025, no retraining) | PR-AUC 0.266 either way; 0.282 with NOAA-20 all season |
| Live rebuild after the first | 138 s -> 16 s on a laptop; 30 s and 287 MB on the 887 MB server |
| Adding NOAA-20 detections (2025, same target) | PR-AUC 0.266 -> 0.280; day-bootstrap 95% CI +0.010 to +0.018 |
| Wheat season 2025 (1 Apr - 31 May) | 17,636 detections, 3.4x the paddy season's 5,215 |
| Wheat model on 2025 | PR-AUC 0.527 vs best rule 0.461; paddy model as it is 0.530 |
| Track record, Tarn Taran, week to 22 Oct 2026 | 50 of 70 flagged areas had a fire within 3 days |
| High-risk areas (35%+), live 2026 | 48% of 2,592 had a fire within 3 days (mean forecast 41%: a little low) |
| Village names joined to the grid | 19,363 villages in 2,448 of 2,455 cells |

## 4. The decisions interviewers probe, with answers

### "Why did you split by season and not randomly?"

Fires cluster in space and time. With a random split, a cell's fire on 3 Nov would be in training
and its neighbour's fire on 3 Nov in testing, so the model would "predict" using the same event.
Splitting by whole seasons tests what we actually need: predicting a season the model has never
seen. Random splits would have given much better-looking, meaningless numbers.

### "How do you know there's no data leakage?"

Two places leakage can hide, both handled in `parali/forecast/features.py`:
- **Features** use `rolling()`, which sums today and earlier days only.
- **Target** uses `forward()`, which sums days t+1 to t+3 only.

`tests/test_features.py::test_no_future_information_in_features` puts 4 fires on 10 Oct and
checks they appear in the target of 7-9 Oct but in no feature before 10 Oct. History features
(`history_rate`) only average seasons *before* the current one.

### "Why PR-AUC and not accuracy or ROC-AUC?"

Only ~5-9% of cell-days have a fire. A model that always says "no fire" is 95% accurate and
useless. ROC-AUC also looks good on rare events because it rewards ranking the many easy
negatives. PR-AUC (average precision) focuses on how well real fire cells rise to the top, which is
exactly how the forecast is used. I also report "fire capture @10%" because officials understand
"if you watch these 10% of areas, you cover 37% of the fires".

### "Why LightGBM? Did you try deep learning?"

Yes. I compared logistic regression, an MLP neural network, random forest, scikit-learn's
HistGradientBoosting, XGBoost, two LightGBM settings and an ensemble. On the validation season they
scored between 0.337 and 0.353 PR-AUC. A day-level bootstrap showed the differences between the
learned models are within noise (LightGBM vs MLP: +0.003, 95% CI -0.034 to +0.044), and retraining
LightGBM with different random seeds alone moves it by about 0.003. So the algorithm matters less
than the features. I chose LightGBM because it was best on validation, trains in ~20 seconds and
gives exact SHAP values through TreeSHAP. Random forest scored slightly higher on the test season,
but I didn't switch, because choosing by the test set would make the test number meaningless.

### "What did tuning change?"

The first LightGBM (learning rate 0.05, 63 leaves) stopped after 25 trees. It learned the very
busy 2020-2021 seasons quickly and did not transfer to the quieter 2024. A slower, smaller, more
regularised model (0.02, 15 leaves, at least 1,000 rows per leaf) trained ~260 trees and improved
validation PR-AUC from 0.341 to 0.351. All tuning used 2024 only.

### "How did you handle class imbalance?"

I compared plain training with `scale_pos_weight` (negatives / positives, about 4.4 in the training seasons) on validation.
Weighting won slightly (0.3507 vs 0.3452), so I kept it. Because weighting distorts probabilities,
I calibrate afterwards.

### "What is calibration and why do you need it?"

A model score of 0.6 doesn't mean a 60% chance. I fit isotonic regression on 2024 to map scores to
observed fire rates. On 2025 the Brier score dropped from 0.074 to 0.041, and predicted vs observed
rates match within about a point in each band. I compared isotonic with Platt scaling using
alternate days of 2024 (isotonic was slightly better). Isotonic creates ties, so ranking uses the
raw score and only the displayed chance uses the calibrated one.

### "Which features matter most?"

From the ablation (remove one group, retrain, measure validation PR-AUC):
past seasons' fires (-0.029) > the cell's own recent fires (-0.011) > neighbours (-0.008) >
calendar (-0.004) > weather (-0.002) > district/state totals (0.000). Farmers burn the same fields
at similar times each year, so last year is the strongest signal. Weather barely helps because I
only use weather observed up to today; forecast rain for the next 3 days is the obvious next step.

### "How do you explain a prediction?"

LightGBM's `pred_contrib=True` returns exact SHAP values (TreeSHAP). For each cell I keep the 3
features that push the risk up most, with their values, and turn them into sentences such as
"15 fire(s) in the 6 surrounding cells over 7 days" (`parali/app/explain.py`).

### "What surprised you?"

Daytime fire detections fell ~17x between 2021 and 2025, while night detections roughly doubled
and rose from 0.2% to 8.1% of all detections. The satellite passes around 13:30, so this fits some
burning moving to times the satellite doesn't see. I tested that with GK2A, a geostationary
satellite that looks every 10 minutes. Between 12:00 and 18:00, 76% of the large-fire pixels came
after 15:00 in 2023, and 99% in 2024 and 2025, after the daytime VIIRS passes. So the fall in VIIRS
counts is not an equal fall in burning. It sees only large fires and says nothing about why, so I
don't claim how much total burning changed ([results](../eval/geostationary/SEASON.md)).

*Follow-up, "how do you know it isn't an artefact?"* My first run failed its own control days: cloud
edges looked like fires. They were colder than the ground around them, which a fire can't be, so I
added one rule, chosen on the control days only, and used it unchanged on the other two years. I also
added fires of known power to real images: the detector finds them equally well at every hour.

### "How would you deploy and maintain it?"

The repo ships a trained model and demo data; `python -m parali serve` starts FastAPI and the map.
There is a verified Docker image and a GitHub Actions CI that runs lint and the tests. Live mode
pulls this season's fires with a FIRMS key every 3 hours, rebuilds the features with the training
code, predicts and scores itself as outcomes arrive (section 9b). `models/meta.json` stores the
data hash, features, parameters and split; MLflow holds the model registry with a
champion/challenger rule, and drift is monitored per season and per week (section 9).

### "What would you do with more time?"

1. Forecast weather (next 3 days) as features.
2. Evening fires from the geostationary satellite in the live forecast.
3. Separate day +1/+2/+3 forecasts and confidence intervals (conformal prediction).
4. Evaluate on more seasons as they come in, especially a busy one.

## 5. Code you must be able to explain line by line

| File | What to know |
| --- | --- |
| `parali/forecast/features.py` | `rolling()` vs `forward()`; why seasons are cells x days matrices; how `adjacency()` builds neighbour sums with a sparse matrix; why `history_rate` uses only earlier seasons |
| `parali/forecast/train.py` | `split()` by season; early stopping on 2024; class-weight trial; `IsotonicRegression`; `explain()` with `pred_contrib` |
| `parali/forecast/metrics.py` | `top_share_by_day()`: per day, take the top 10% of cells, count hits and fires |
| `parali/forecast/compare.py` | how the bootstrap resamples whole days; how the ablation removes feature groups |
| `parali/pipeline/firms.py` | cleaning rules: drop low confidence, keep `type = 0`, keep the season, map to H3 |
| `parali/app/store.py` | how the API finds a cell's reasons and 14-day history |

Practice: open `features.py`, close your notes, and explain `rolling()` and `forward()` with a
5-day example on paper. Do the same for `top_share_by_day()`.

## 6. Limitations to state before they are pointed out

- Predicts **satellite-detected** fires; some burning may be missed (see section 4).
- The test season was much quieter (4.9% fire rate) than training seasons (14-21%).
- Weather is observed only, not forecast.
- District boundaries are from an older release (no Malerkotla, for example).
- Hyperparameters were tuned lightly by hand on validation, not by a full search.

Saying these first shows you understand your own system.

## 7. Phase 2: agents, MCP, and a feature I removed

### Numbers to remember

| What | Value |
| --- | --- |
| MCP tools | 8: dates, risk, explanations, fires, district summary, bulletin, Delhi smoke, unreported burns |
| Chronos-Bolt zero-shot vs LightGBM (validation PR-AUC) | 0.286 vs 0.351 |

### Questions and answers

**"Why are bulletin numbers written by code, not the LLM?"** The analyst step computes every
figure; the LLM may only phrase them, must pass a JSON schema, and every number must exist in the
facts. A small model still produced contradictions and broken Hindi, so the default is a
deterministic template and the LLM writer is opt-in.

**"What is MCP and why add it?"** Model Context Protocol is a standard way for AI assistants to
call external tools. Exposing get_risk, explain_cell, daily_bulletin, delhi_smoke and
unreported_burns means any MCP client can answer "where should Sangrur's teams go today, and how
much is this hurting Delhi?" with live project data.

**"You compared a foundation model. What happened?"** Chronos-Bolt, zero-shot, beat the rule that
uses the same information (a cell's own history) but lost to LightGBM (+0.068 PR-AUC, CI above
zero) because it sees one cell at a time and can't use neighbours, the second-strongest signal.

**"Your history shows a RAG assistant, voice input and a fine-tuned LLM. Why did you remove
them?"** They worked and were evaluated (retrieval recall@1 0.95 with a multilingual reranker;
Whisper small WER 0.57 in Hindi; LoRA took guardrail-passing answers from 0 to 19 of 37). But the
users of this dashboard are officers deciding where to send teams, and a scheme Q&A bot answers a
question they rarely ask. Keeping it would have meant a 1 GB model download, slow first answers
and a big maintenance surface for little use. I replaced it with features that change a decision:
Delhi smoke attribution and unreported-burn checks. Building something, measuring it and then
cutting it is part of product work; the code stays in the history.

## 8. Satellite images: burn scars, and burns the fire satellite misses

### Pitch addition (20 seconds)

> I fine-tuned NASA and IBM's Prithvi geospatial foundation model to map burn scars. On NASA's
> labelled data it beats a U-Net and the same network without pre-training by 5 IoU points. In
> Punjab it failed, so I built what does work there: Sentinel-2 change detection with
> positive-unlabeled learning, using VIIRS detections as free labels. It ranks burned 400 m blocks
> with AUC 0.79-0.86 in areas it never saw, and flags burn-like fields where VIIRS saw nothing, as
> places to check.

### Numbers to remember

| What | Value |
| --- | --- |
| Burn-scar IoU: Prithvi fine-tuned / scratch / U-Net / frozen | **0.758** / 0.706 / 0.700 / 0.627 |
| Gain from pre-training (paired bootstrap) | +0.052 IoU, 95% CI +0.029 to +0.084 |
| Punjab: share of post-harvest land the US-trained model flags as burned | 81-96% (domain shift) |
| Unreported burns: leave-one-area-out AUC (model / newly-dark rule) | Tarn Taran 0.830 / 0.820, Sangrur 0.859 / 0.851, Kaithal 0.793 / 0.656 |
| Candidates per VIIRS-detected block (2025, 3 areas) | 4.8 (4,493 vs 930), at the top-5% score threshold |

### Questions and answers

**"Why a foundation model for burn scars?"** Labelled satellite data is scarce and expensive.
Prithvi was pre-trained on a huge unlabelled HLS archive by hiding 75% of image patches and
reconstructing them, so it already knows what fields, water, cloud and soil look like in these six
bands. Fine-tuning needs far fewer labels than training from scratch.

**"How do you know pre-training helped, and not just a bigger model?"** I trained the identical
architecture from random weights with the same data, steps and seed: 0.706 vs 0.758. A paired
bootstrap over the 264 validation scenes puts the gain at +0.03 to +0.08 IoU. The U-Net, with 6x
fewer parameters, matched the un-pre-trained transformer, so architecture alone bought nothing.

**"The model fails in Punjab. Isn't that a problem?"** It's a useful result. US training scenes
show black scars in green or grey landscapes; in Punjab in November every harvested field is brown
stubble or bare soil, so the model calls 81-96% of the land burned. So it isn't on the dashboard.

**"Then how do you find burns VIIRS missed?"** Three changes. (1) Work at the scale the labels are
accurate to: VIIRS locations are good to ~375 m, so features are per 400 m block, not per pixel
(pixel-level matching gave 1.1x enrichment; block-level gives AUC 0.82). (2) Use the direction of
change: harvest makes a field paler, burning makes it darker in visible and NIR. (3) Learn from
positive-unlabeled data: blocks with a VIIRS detection between two images are certain positives;
the rest are unlabeled, with hidden burns among them. A classifier for "detected vs the rest"
ranks blocks by how burned they look.

**"Why not just count how many burns VIIRS misses?"** I tried: the Elkan-Noto correction divides
scores by c, the average score of known positives. Here c came out at 0.004, which would mean
VIIRS sees under 1% of burns. That's absurd, so I don't report a count. A visual audit also showed
some candidates could be freshly ploughed fields. So the product says "places to check", ranks
them, and shows 40 per area. Field labels would turn it into a measured miss rate.

**"How did you test it?"** Leave-one-area-out: each of the three areas is scored by a model that
never saw it. The learned model matters most where the hand rule breaks (Kaithal 0.66 -> 0.79).

### Limitations to state first

- No Punjab ground truth: neither model's precision on burned fields is measured there.
- Three study areas, not the whole of both states (about 8 minutes of downloads per area-season).

## 9. Phase 4: running it like a product

### Numbers to remember

| What | Value |
| --- | --- |
| MLflow | Forecast comparison, production model, burn scars, smoke, unreported burns; registered model with `champion` alias |
| 2025 drift | 14 of 26 features major (PSI > 0.25), score PSI 0.62, yet lift 5.4x and calibration within 10% |
| Early warning | Weekly score PSI 0.83 in the first week of 2025 (2024: 0.08) |

### Questions and answers

**"Your inputs drifted massively. Why didn't you retrain?"** Because drift is a symptom, not a
verdict. I tie actions to impact: retrain only if lift falls more than 25% below validation,
recalibrate if predicted rates are off by more than 30%. In 2025 the fire counts fell by 80%+ but
fell everywhere together, so the ranking held (lift 5.4x vs 4.1x on validation) and probabilities
were within 10%. The action is to investigate the satellite data source, which matches the
daytime-detection drop found in Phase 1.

**"How do you detect drift before you have labels?"** Prediction drift. Score PSI needs no
outcomes. I compare each week with the same weeks of past seasons, because comparing October
with the whole season flags the normal start of burning as drift (my first version did exactly
that). With that fix, 2025 is flagged in its first week.

**"What is a champion/challenger rule and why only validation?"** A new model version becomes
the served one only if it beats the current one on the validation season. The test season is
for the final report; choosing with it would leak it into model selection.

**"What broke when you tested Docker properly?"** Running as a non-root user, as Hugging Face
Spaces do, made downloads fail: libraries write caches under HOME, which was `/`. Setting HOME
inside a writable folder fixed it. Tests that only run as root would never have caught it.

**"Why does the dashboard look like this?"** It's a monitoring tool, so it uses a dark
"control room" layout where the data is the brightest thing on screen. Colour has one job each:
lime only for interface state (selection, focus, the current day), one orange ramp for risk
(brighter = riskier, checked for monotone lightness and contrast on the dark map), status colours
with text labels for alert levels, and hollow amber rings for "places to check" so they are never
confused with detected fires. Still plain JavaScript, three files, no build step.

### Limitations to state first

- The Hugging Face Space and CI need the owner's accounts to go live; both are scripted and
  tested locally.

## 9a. Smoke reaching Delhi: "so what does this mean for the air?"

### Numbers to remember

| What | Value |
| --- | --- |
| 2025 test MAE, µg/m³: season average / weather only / weather + fires | 34.7 / 33.2 / **32.6** (smoky weeks 49.0 / 49.5 / **46.7**) |
| Fires' share of Delhi PM2.5, 2025 | 7-13% average, 10-21% in the smoky weeks |
| Baseline available at forecast time (measured 4 days before) | MAE 44.8 |

**"How do you know how much of Delhi's pollution comes from the fires?"** I don't measure it
directly; I estimate it with a counterfactual. The model predicts Delhi's PM2.5 from the weather
and the fires upwind in the 3 days before, each fire weighted by how directly the wind blows from it
to Delhi. Setting the fires to zero gives the PM2.5 without them; the difference is the share.

**"Why a range and not one number?"** Burning and smog-trapping weather peak in the same weeks.
With day of season in the model, the season curve absorbs part of the fires' average effect (low
estimate); without it, the fires keep it but accuracy drops (high estimate). Showing 7-13% is
honest; showing "10.0%" would claim a precision the data doesn't have.

**"Why not one big gradient-boosted model?"** I tried. It was worse than weather alone: VIIRS
counts fell about 10x between the training and test seasons, trees can't extrapolate to unseen
count levels, and they used counts as a proxy for the week of the season. An additive model, a
LightGBM for the weather plus a non-negative log-linear fire term fitted by backfitting,
extrapolates smoothly and makes the counterfactual clean.

**"Yesterday's measurement beats your model. Is it useful?"** Only data available at forecast
time is a fair baseline, and the public measurements arrive 3-4 days late. Against "same as 4 days
ago" the model cuts the error from 44.8 to 32.6. And no measurement can tell you the fires' share.

## 9b. Live mode: "does it work today, or only on old data?"

**Q: Your test season is 2025. Is this just a replay?**
No. With a free NASA key the app fetches this season's near-real-time fire points (same VIIRS
sensor as training) and forecast weather, builds features with the exact training code, and
scores today. It rebuilds every 3 hours. 2025 stays as the replay because it is the only season
with a complete, untouched test.

**Q: How do you evaluate a season that hasn't finished?**
A forecast for day d is about d+1..d+3, so its label exists only once data for d+3 does. Days up
to (last data - 3) are scored; the last three are shown as "not known yet" rather than as zero
fires, which would be a silent label error. The whole of 2026: 0.324 vs 0.231 PR-AUC against the best
simple rule.

**Q: PR-AUC 0.324 in 2026 vs 0.266 in 2025: did the model get better?**
No, and I would not claim that. It is the same model. PR-AUC moves with how common fires are, and
2026 had slightly more (5.4% of cell-days against 4.9%). The comparable signal is the margin over the
rule on the same days, which held. That is the online-evaluation habit: compare against a
baseline on identical data, not against last year's headline.

**Q: What breaks in production that didn't in the notebook?**
API limits (FIRMS allows 5 days per request: windowed fetches, caching of settled windows),
outages (keep serving the last good build and expose the error), and caches (build-versioned
URLs so browsers never show an old forecast as new). The key is a secret in `.env` or a Space
secret, never in git. And the one I did not expect: the satellite itself (next question).

**Q: Tell me about something that failed silently.**
The live season stopped at 2 November 2026 and nothing reported an error. NOAA had switched off
S-NPP, the satellite my model learned from, and NASA's API kept answering politely with a header and
no rows. I checked every satellite's last date, then asked whether NOAA-20, the same sensor 50 minutes
later, could replace it. I did not assume so: I replayed 2024 and 2025 as if S-NPP had stopped, with
the saved model, and the score held (0.266 either way on 2025). Only then did I switch.
*Lesson:* "no error" is not "working"; watch the date of the newest data, not just the status code.

**Q: Why not use the two-satellite model you had already trained?**
It scores better, but it needs both satellites on the same days, and one of them no longer exists. A
model fed half its input would see half the fires. One satellite in place of one satellite keeps the
counts comparable with training.

**Q: How do you run this on a server with 887 MB of RAM next to two other apps?**
I measured first: nearly all of a rebuild was SHAP explanations for days that had not changed. Now a
rebuild explains only changed rows, which gives the identical file (I compared them) in 16 seconds
instead of 138. It runs in its own process so the memory is given back, the container has a hard limit,
and it stops between seasons.

**Q: What did testing on the real server find?**
A bug no test on my laptop could show. `git archive` on Windows had changed the line ends of the model
file, and LightGBM on Linux could not read it. The site looked fine, because it serves precomputed
files; the first rebuild of the next season would have failed. The model files are now marked as
binary in `.gitattributes`, with a test.

## 9c. December 2026: from a model to a product

Five stories, each with the skill it shows. Tell them as problem -> what I did -> number.

1. **Product judgement.** An outside review found the dashboard was built for ML reviewers: the
   header showed PR-AUC to district officers, and the "highest risk" list read "Tarn Taran,
   Punjab" seven times with no way to tell where to go. I rebuilt it around one question, *where
   should I act today in my district?*: a district picker, today's numbers, areas named by block
   and villages (19,363 villages joined to the H3 grid), plain risk levels that match the legend,
   a track record ("50 of 70 flagged areas burned"), Copy for WhatsApp, CSV and print, the whole
   interface in English, Hindi and Punjabi, and a phone layout.
2. **Safety and trust.** Anyone could approve an official bulletin under any name: approval now
   needs a shared code. The invented-number check read only the English bulletin: it now reads
   all three languages, with a test. A failed satellite refresh was invisible: there is a
   freshness banner. The "possible unreported burns" layer could get farmers blamed for ploughed
   fields: it is behind a research toggle, off on public servers.
3. **A controlled experiment.** "Does a second satellite help?" NOAA-20 passes ~50 minutes after
   S-NPP. Same target, same settings, only the input data changes: PR-AUC 0.266 -> 0.280, and a
   paired bootstrap over test days keeps the gain between +0.010 and +0.018. I did not ship it to
   production at once, and in November S-NPP was switched off, so a model that needs both could
   not have kept running. *Knowing when not to ship* is the point of this story; section 9b has the
   sequel.
4. **A finding about the world.** Extending the pipeline to the wheat season showed that in 2025
   satellites saw 3.4x as many fires in April-May as in the paddy season everyone talks about.
   The paddy model transfers as it is (PR-AUC 0.530 vs best rule 0.461). Careful phrasing: these
   are satellite-detected fires, and a shift of burning to times the satellite does not pass over
   can explain part of the paddy fall.

**MCP, in one sentence:** the same forecast powers three interfaces: a REST API for the
dashboard, Telegram and email for officers, and an MCP server so any AI assistant can use it as a
tool ("which villages in Sangrur should teams visit tomorrow?").

**"Is anyone using it?"** Say it straight: not yet. It is built so a district could use it on day
one, and the field-report button is how real use would be measured. Never overclaim this.

**Model choice, asked again:** 7 families, a foundation model, an ensemble, and in December
LambdaRank, CatBoost and random forest on one and two satellites
([challengers](../eval/challengers/RESULTS.md)). The gains came from data (the second satellite),
not from swapping algorithms.

5. **A release that broke for returning visitors.** After a new logo went live, my own check in a clean
   browser looked right, but anyone who had visited before saw the logo fill the screen: their browser
   drew the new page with the old stylesheet it had saved. I reproduced it with the old file, then fixed
   the cause (page, styles and scripts are now checked with the server on every visit) and the damage
   (the images carry their real size, so the page survives without its stylesheet). *Lesson:* test an
   update as someone who had the old version open.

## 10. Questions to ask back

- "How do you handle distribution shift between training and production data in your team?"
- "Do you evaluate models on time-based splits?"
- "How do you decide when a simpler model is good enough?"
