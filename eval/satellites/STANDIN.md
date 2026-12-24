# Can NOAA-20 stand in for S-NPP?

S-NPP was switched off for good on 2 November 2026. This replays two finished seasons as if it had
stopped then, with the saved production model and no retraining. Each row is scored on the fires
its own satellite saw, so compare the model with the rule in the same row.

| Days | Fire data | PR-AUC | best rule | Caught, top 10% | best rule | Mean forecast | Happened |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2025, whole season | S-NPP all season | 0.266 | 0.191 | 36.8% | 33.6% | 5.4% | 4.9% |
| 2025, whole season | S-NPP, NOAA-20 from 3 Nov | 0.266 | 0.193 | 36.9% | 33.3% | 5.4% | 5.1% |
| 2025, whole season | NOAA-20 all season | 0.282 | 0.207 | 37.2% | 33.9% | 5.5% | 5.3% |
| 2025, from 3 Nov | S-NPP all season | 0.231 | 0.187 | 29.4% | 29.5% | 5.6% | 5.0% |
| 2025, from 3 Nov | S-NPP, NOAA-20 from 3 Nov | 0.253 | 0.202 | 30.1% | 29.5% | 5.6% | 5.6% |
| 2025, from 3 Nov | NOAA-20 all season | 0.257 | 0.206 | 30.3% | 29.6% | 5.7% | 5.6% |
| 2024, whole season | S-NPP all season | 0.351 | 0.242 | 43.3% | 35.0% | 8.6% | 8.6% |
| 2024, whole season | S-NPP, NOAA-20 from 3 Nov | 0.441 | 0.327 | 43.2% | 37.8% | 8.9% | 9.6% |
| 2024, whole season | NOAA-20 all season | 0.441 | 0.331 | 42.8% | 37.5% | 9.0% | 9.7% |
| 2024, from 3 Nov | S-NPP all season | 0.378 | 0.264 | 43.1% | 33.8% | 9.1% | 9.7% |
| 2024, from 3 Nov | S-NPP, NOAA-20 from 3 Nov | 0.447 | 0.350 | 42.9% | 38.3% | 9.6% | 10.7% |
| 2024, from 3 Nov | NOAA-20 all season | 0.448 | 0.351 | 42.9% | 38.3% | 9.6% | 10.7% |

2025 is the unseen season. 2024 was used for early stopping and calibration, so it only shows
whether the pattern repeats. Mean forecast and happened are shares of cell-days with a fire in the
next 3 days.

Code: `parali/forecast/standin.py`.
