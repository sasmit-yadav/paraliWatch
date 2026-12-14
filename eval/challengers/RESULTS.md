# Challengers to the production model (same split, S-NPP target)

Picked on the 2024 validation season: **LightGBM (production settings)** on **S-NPP + NOAA-20** data
(validation PR-AUC 0.374). On the unseen 2025 season it scores
0.280 against 0.266 for production LightGBM on S-NPP; resampling the test days,
the difference is +0.014 (95% interval +0.010 to +0.018): a real gain.

| Data | Model | PR-AUC 2024 (choose) | PR-AUC 2025 (test) | Fires caught, top 10% | Precision, top 10% |
| --- | --- | --- | --- | --- | --- |
| S-NPP | LightGBM (production settings) | 0.351 | 0.266 | 36.8% | 16.2% |
| S-NPP | CatBoost (depth 6, class weight) | 0.343 | 0.269 | 36.7% | 16.3% |
| S-NPP | Random forest (200 trees, depth 14, balanced) | 0.338 | 0.269 | 37.3% | 16.3% |
| S-NPP | LightGBM LambdaRank (ranks areas within each day) | 0.304 | 0.145 | 35.1% | 15.4% |
| S-NPP + NOAA-20 | LightGBM (production settings) | 0.374 | 0.280 | 38.5% | 17.0% |
| S-NPP + NOAA-20 | CatBoost (depth 6, class weight) | 0.368 | 0.284 | 38.8% | 17.1% |
| S-NPP + NOAA-20 | Random forest (200 trees, depth 14, balanced) | 0.365 | 0.284 | 39.2% | 17.3% |
| S-NPP + NOAA-20 | LightGBM LambdaRank (ranks areas within each day) | 0.327 | 0.155 | 36.7% | 16.3% |

**Reading the table.** Choosing on 2024 keeps production LightGBM; the improvement comes from the
second satellite's data (+0.014, real), not from another algorithm. CatBoost and random forest land
within 0.004 of LightGBM on 2025 with either data, inside the noise of the earlier bootstrap tests,
and LightGBM keeps exact SHAP reasons and fast training. LambdaRank's PR-AUC is not comparable:
its scores rank areas within a day and mean nothing across days, so read its *fires caught in the
top 10%* (a within-day measure), where it is still below LightGBM (35.1% vs 36.8%).

Earlier comparison (7 families, Chronos-Bolt, an ensemble): `eval/model_comparison/`. Code:
`parali/forecast/challengers.py`.
