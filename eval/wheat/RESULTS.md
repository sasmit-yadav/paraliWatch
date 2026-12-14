# Wheat-residue season (1 Apr - 31 May): unseen 2025 season

A model trained on wheat seasons scores PR-AUC 0.527 and catches
32.8% of the next 3 days' fires in the top 10% of areas, against
0.461 and 29.3% for the best simple rule. The paddy
model applied as it is scores 0.530. Base rate: 15.7% of
area-days have a fire in the next 3 days.

| Method | PR-AUC | Fires caught, top 10% | Precision, top 10% |
| --- | --- | --- | --- |
| Wheat model | 0.527 | 32.8% | 37.0% |
| Paddy model, as it is | 0.530 | 31.6% | 36.4% |
| Best simple rule | 0.461 | 29.3% | 34.8% |

Calibrated on 2024 (isotonic): Brier 0.1004.

**The wheat season is now the bigger one.** Paddy-season detections fell about 16x from 2021 to
2025, but wheat-season detections did not: in 2025 the satellite saw 3.4x as many fires
in April-May as in 15 Sep - 15 Dec.

S-NPP fire detections in the study area:

| Year | Wheat (1 Apr - 31 May) | Paddy (15 Sep - 15 Dec) | Wheat / paddy |
| --- | --- | --- | --- |
| 2019 | 19,176 | 49,867 | 0.4x |
| 2020 | 12,856 | 76,280 | 0.2x |
| 2021 | 13,885 | 84,206 | 0.2x |
| 2022 | 15,729 | 49,510 | 0.3x |
| 2023 | 13,430 | 33,114 | 0.4x |
| 2024 | 16,693 | 10,709 | 1.6x |
| 2025 | 17,636 | 5,215 | 3.4x |

Weather is NASA POWER here (Open-Meteo ERA5 for paddy). Train 2020-2023, early stopping and
calibration on 2024, scored once on 2025. The model is saved in `models/wheat/`; the dashboard does
not serve the wheat season yet. Code: `parali/forecast/wheat.py`.
