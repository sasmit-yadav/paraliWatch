# Do evening fires improve the forecast?

GK2A shows large fires that burn after the daytime VIIRS passes
([Evening fires](../geostationary/SEASON.md)). Two questions, tested on the unseen 2025 season. An
experiment: the live model does not change.

## 1. Forecasting VIIRS fires: no gain

Today's target, best model (S-NPP + NOAA-20 features), with and without six evening-fire features.

| | PR-AUC | Fire capture @10% |
| --- | --- | --- |
| Without evening fires | 0.280 | 38.5% |
| With evening fires | 0.280 | 38.7% |

Difference +0.0002 (95% interval -0.0006 to +0.0010, resampling days).

## 2. Forecasting large evening fires: a simple rule wins

New target: a large fire after 15:00 in the cell in the next 3 days (1.5% of cell-days).

| Method | PR-AUC | Evening-fire capture @10% |
| --- | --- | --- |
| **Rule: evening fires in and around the cell, last 3 days** | **0.328** | **72%** |
| Model trained on evening fires, all features | 0.212 | 55% |
| Today's VIIRS forecast | 0.142 | 41% |
| Rule: VIIRS fires in and around the cell, last 3 days | 0.116 | 41% |
| Model trained on evening fires, VIIRS features only | 0.057 | 32% |

The evening rule beats today's forecast by +0.19 PR-AUC (0.14-0.23) and the new model by +0.12
(0.08-0.16). The rules are not trained, so every season is a fair test of them:

| Season | Evening rule: PR-AUC, capture | VIIRS rule: PR-AUC, capture |
| --- | --- | --- |
| 2023 | 0.112, 54% | 0.045, 51% |
| 2024 | 0.178, 51% | 0.034, 41% |
| 2025 | 0.328, 72% | 0.116, 41% |

The new model could learn from 2023 only, the first year of the open archive, when the fires came
earlier in the day. That may be why it loses to the rule; it was not tested.

## What to do with it

Keep the forecast as it is. If evening fires are added to the site, add them as their own layer with
the simple rule, not as model features. First check that live GK2A images arrive in time.

## Limits

- Large fires only, north of 28.4 N. Cells further south count as "no evening fire", which makes
  every method look better at ranking than it would inside the covered area alone.
- Cloud hides evening fires; a cloudy evening counts as no fire.
- The comparisons with the evening rule and the table by season were added after the first run showed
  the rule ahead. The rule itself was in the test from the start.

Reproduce: `python -m parali.forecast.evening` (~10 minutes). Numbers: `results.json`.
