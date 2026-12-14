# NOAA-20 detections: do they help? (unseen 2025 season)

Adding NOAA-20 detections **improves** the forecast of the same S-NPP target (PR-AUC 0.266 -> 0.280). Resampling the
test days 1,000 times, the gain is +0.014 with a 95% interval of +0.010 to +0.018
(the interval excludes zero; C beats A in 100% of resamples).

| Model | PR-AUC | best rule | Fires caught, top 10% | best rule | Precision, top 10% | Base rate |
| --- | --- | --- | --- | --- | --- | --- |
| A: S-NPP only (production) | 0.266 | 0.191 | 36.8% | 33.6% | 16.2% | 4.9% |
| C: S-NPP + NOAA-20 features, S-NPP target | 0.280 | 0.230 | 38.5% | 37.2% | 17.0% | 4.9% |
| B: S-NPP + NOAA-20 features and target | 0.414 | 0.340 | 38.5% | 36.8% | 26.7% | 8.4% |

A and C forecast the same thing and can be compared directly. B forecasts fires seen by either
satellite (a higher base rate), so compare it with its own best rule, not with A.

Fire detections in the study area per season (15 Sep - 15 Dec, after filtering):

| Season | S-NPP | NOAA-20 | ratio |
| --- | --- | --- | --- |
| 2019 | 49,867 | 49,957 | 1.00 |
| 2020 | 76,280 | 78,080 | 1.02 |
| 2021 | 84,206 | 83,678 | 0.99 |
| 2022 | 49,510 | 52,928 | 1.07 |
| 2023 | 33,114 | 35,743 | 1.08 |
| 2024 | 10,709 | 12,240 | 1.14 |
| 2025 | 5,215 | 5,418 | 1.04 |

Same LightGBM settings as production; train 2020-2023, early stopping on 2024, scored once on
2025. Code: `parali/forecast/satellites.py`.
