# Learning guide: every AI concept in this project, where it lives, and what it showed

Use this page to study the project or to prepare for questions about it. Each concept has a
plain-language explanation, the file that implements it, the document with the details, and the
result it produced here. Read the sections in order: each builds on the previous one.

Suggested route through the docs:
[README](../README.md) -> [Architecture](ARCHITECTURE.md) -> [Model selection](MODEL_SELECTION.md)
-> [Live mode](LIVE.md) -> [Smoke](SMOKE.md) -> [Burn scars](BURN_SCARS.md)
-> [Unreported burns](HIDDEN_FIRES.md) -> [Agents and MCP](AGENTS_AND_MCP.md)
-> [Operations](OPS.md) -> [Interview guide](INTERVIEW_GUIDE.md).

---

## 1. Data and problem framing

| Concept | In plain words | Where | Result here |
| --- | --- | --- | --- |
| Problem framing | Turn "help officials act early" into a prediction target: will this cell see a fire in the next 3 days? | `parali/forecast/features.py` | Binary target per cell-day, 1.2M rows |
| Spatial indexing (H3) | Cover the map with equal-area hexagons so every place has neighbours at equal distances | `parali/pipeline/grid.py` | 2,455 cells over 43 districts |
| Data leakage | Using information that wouldn't exist at prediction time; makes offline scores look better than reality | `features.py`, `tests/test_features.py` | Every feature uses only data up to the prediction day, checked by a test |
| Time-based split | Train on the past, test on a later period, never on random rows | `parali/config.py` | Train 2020-23, validate 2024, test 2025 |

## 2. Classical machine learning

| Concept | In plain words | Where | Result here |
| --- | --- | --- | --- |
| Gradient boosting (LightGBM) | Many small decision trees, each fixing the errors of the previous ones | `parali/forecast/train.py` | Chosen model, PR-AUC 0.266 on 2025 |
| Baselines | Simple rules a model must beat to be worth its cost | `train.py` (`BASELINES`) | Best rule 0.191 |
| Model comparison | Same data, same split, many model families | `parali/forecast/compare.py` | 7 families, all learned models statistically tied |
| Class imbalance | Fires are rare (5-18% of rows), so weight positives more | `train.py` | Weighted training chosen on validation |
| PR-AUC, lift, capture@k | Metrics for rare events and for "check the top 10% first" | `parali/forecast/metrics.py` | Top 10% of cells hold 36.8% of fires |
| Calibration (isotonic vs Platt) | Turn scores into probabilities that match reality | `train.py` | Brier 0.074 -> 0.041 |
| Bootstrap confidence intervals | Resample days to see if a difference is real or noise | `compare.py` | Model beats best rule by +0.112 (CI +0.067 to +0.157) |
| Ablation | Remove feature groups to see what matters | `compare.py` | Past seasons' and neighbours' fires matter most |
| SHAP explanations | Split each prediction into per-feature contributions | `train.py` (`explain`) | Top 3 reasons shown for every cell |

## 3. Foundation models

| Concept | In plain words | Where | Result here |
| --- | --- | --- | --- |
| Time-series foundation model, zero-shot | A model pre-trained on many time series, used without training on ours | `parali/forecast/foundation.py` | Chronos-Bolt beats the own-cell rule, loses to LightGBM (can't see neighbours) |
| Vision Transformer (ViT) | Images cut into patches, processed like words in a sentence | `parali/detect/prithvi_mae.py` | Prithvi-EO-2.0 encoder |
| Masked autoencoder pre-training | Learn by hiding 75% of an image and reconstructing it | (pre-trained by NASA/IBM) | Our equivalence check: reconstruction loss 0.043 vs 0.83 random |
| Transfer learning: frozen vs fine-tuned vs scratch | How much of a pre-trained model to reuse | `parali/detect/train.py` | Fine-tuned 0.758 IoU > scratch 0.706 > frozen 0.627 |

## 4. Computer vision

| Concept | In plain words | Where | Result here |
| --- | --- | --- | --- |
| Semantic segmentation | A label for every pixel (burned / not burned) | `parali/detect/models.py` | U-Net 0.700 IoU, Prithvi 0.758 |
| U-Net | Encoder-decoder CNN with skip connections | `models.py` | Strong baseline with 6x fewer parameters |
| Dice + cross-entropy loss | Losses that cope with small burned areas | `parali/detect/train.py` | No-data pixels ignored (tested) |
| IoU | Overlap of predicted and true areas | `train.py`, `compare.py` | Paired bootstrap CI for every gap |
| Domain shift | A model trained in one place fails in another | `parali/detect/punjab.py` | US wildfire model flags 81-96% of post-harvest Punjab as burned |
| Satellite data access (STAC, COGs) | Search and read only the needed pixels from cloud-hosted images | `parali/detect/sentinel.py` | Sentinel-2 tiles read without an account |
| Change detection | Compare two images of the same place to find what changed | `parali/detect/hidden.py` | Burned fields go dark in NIR and visible; harvested ones go pale |
| Spectral indices (NBR, MIRBI) | Band ratios designed to highlight burned ground | `hidden.py` | MIRBI change alone: AUC 0.83 at 400 m blocks |

## 5. Learning with weak and indirect labels

| Concept | In plain words | Where | Result here |
| --- | --- | --- | --- |
| Weak supervision | Use labels from another, imperfect source instead of hand labels | `parali/detect/hidden.py` | VIIRS detections label Sentinel-2 blocks |
| Matching the label's scale | Compute features at the resolution the labels are accurate to | `hidden.py` | Single pixels: 1.1x enrichment; 400 m blocks: AUC 0.82 |
| Positive-unlabeled (PU) learning | Known positives vs "everything else", which hides some positives | `hidden.py` | Leave-one-area-out AUC 0.79-0.86 |
| Elkan-Noto correction (and when it fails) | Rescale PU scores into probabilities with c = P(labelled given positive) | `hidden.py` (tried, rejected) | c = 0.004 (VIIRS would see under 1% of burns): scores too weakly separated, so no count of missed fires is claimed |
| Spatial hold-out | Test in a place the model never saw | `hidden.evaluate` | Shows the learned model holds where a hand rule fails (Kaithal 0.79 vs 0.66) |

## 5b. Causal-style estimates from observational data

| Concept | In plain words | Where | Result here |
| --- | --- | --- | --- |
| Additive models and backfitting | Fit a sum of parts, each to what the others leave unexplained | `parali/smoke/model.py` | LightGBM weather part + log-linear fire part |
| Shape constraints | Build domain knowledge in: more fires can't mean less smoke | `model.py` (beta >= 0) | Non-negative regression on the fire term |
| Counterfactual attribution | Predict with and without the cause; the difference is its share | `model.py` (`share`) | Fires added 7-13% of Delhi's PM2.5 in 2025, 10-21% in the smoky weeks |
| Confounding with seasonality | Two things peaking together make each other's effect hard to separate | [Smoke, section 3](SMOKE.md) | Shown as a low-high range, not one number |
| Fair baselines | Compare only with what is available when the forecast is made | `model.evaluate` | Beats "measured 4 days ago" (44.8 -> 32.6 MAE); yesterday's value is not available in time |
| Physical feature design | Encode how the world works: wind carries smoke from fire to city | `model.fire_points` | Each fire weighted by the cosine between wind and the fire-to-Delhi direction |

## 6. Agents and tools

| Concept | In plain words | Where | Result here |
| --- | --- | --- | --- |
| Multi-agent workflow (LangGraph) | Several steps with their own role and state | `parali/agents/bulletin.py` | Monitor -> analyst -> writer bulletin, EN + HI |
| Structured outputs | The LLM must return data matching a schema | `bulletin.py` (Pydantic) | Numbers come from code, not the LLM |
| Human in the loop | An official approves before publishing | `/api/bulletin/approve` | Approval recorded with name and time |
| Tool use via MCP | A standard way for AI assistants to call our functions | `parali/agents/mcp_server.py` | 8 tools (risk, explanations, bulletin, Delhi smoke, unreported burns...) |
| Output checks for LLM text | Reject generated text whose numbers aren't in the facts or whose Hindi isn't Devanagari | `bulletin.py` | Falls back to the template when a check fails |

## 7. Removed: retrieval, speech and fine-tuning

An earlier version had a scheme Q&A assistant: hybrid retrieval with a multilingual reranker,
GraphRAG, guardrails, an LLM judge, Whisper speech input, and a small LLM fine-tuned with LoRA and
DPO. It was removed because officers in this workflow rarely need it. The code and evaluations
are in the git history (before the commit "Remove the scheme Q&A assistant").

## 9. Operations (MLOps / LLMOps)

| Concept | In plain words | Where | Result here |
| --- | --- | --- | --- |
| Experiment tracking | Every run's settings, metrics and files in one place | `parali/ops/tracking.py` | Forecast, burn-scar, smoke and unreported-burn experiments in MLflow |
| Model registry, champion/challenger | Versioned models; a new one goes live only if it is better | `tracking.py` | Rule unit-tested |
| Drift (PSI, KS) | Has the input or output distribution changed? | `parali/ops/drift.py` | 2025: big input drift, ranking still holds |
| Testing and CI | Automatic checks on every change | `tests/`, `.github/workflows/ci.yml` | Unit tests for leakage, metrics, wind alignment, burn signal, the APIs |
| Online evaluation, live data | Run the model on data arriving now and score it as answers come in | `parali/live.py` ([Live mode](LIVE.md)) | 2026 so far: PR-AUC 0.227 vs rule 0.144 |
| Containers and deployment | Same environment everywhere; public demo | `Dockerfile`, `deploy/huggingface/` | Image verified; Space script tested |

## 10. Not covered (and why)

- **Training or fine-tuning LLMs**: tried with LoRA and DPO and removed with the assistant (see
  section 7); nothing in the current product needs an LLM to work.
- **Image generation (diffusion)**: no use in this problem.
- **Vision-language models**: the burn-scar task needs pixel masks, which a segmentation model
  gives directly.
- **Graph neural networks**: the hexagon grid is a graph; neighbour features already carry most
  of that signal (see the ablation). A GNN would be a reasonable next experiment.
- **Conformal prediction** (guaranteed uncertainty intervals) for the forecast: listed in the
  roadmap.
