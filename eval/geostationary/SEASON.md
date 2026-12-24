# When do the large fires burn? GK2A over the whole 2025 season

**99% of the large-fire pixels GK2A saw between 12:00 and 18:00 came after 15:00** (95% interval
97.4-99.7%, resampling days). VIIRS makes its daytime passes at about 12:50-14:30. The five-day test
([RESULTS.md](RESULTS.md)) was not a fluke: without those five days it is 98% (95.9-99.7%).

An experiment. The forecast, the live site and the demo data do not use it.

## Result

Every day from 1 October to 30 November 2025, one image every 20 minutes, 55 MW threshold fixed
beforehand. Large-fire pixels per image, corrected for cloud:

| Local time (IST) | 12 | 13 | 14 | 15 | **16** | 17 | 18 | 19 | 20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Season (61 days) | 0.02 | 0.01 | 0.08 | 0.49 | **7.16** | 2.91 | 0.02 | 0.03 | 0.00 |
| Control (14 days: 17-23 Sep, 1-7 Dec) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.03 | 0.00 | 0.00 | 0.00 |

| Which days | Days | 12:00-15:00 | 15:00-18:00 | Share after 15:00 (95% interval) |
| --- | --- | --- | --- | --- |
| All | 61 | 0.04 | 3.54 | 98.9% (97.4-99.7) |
| Without the five test days | 56 | 0.04 | 2.32 | 98.3% (95.9-99.7) |
| Cloudless days only | 43 | 0.03 | 4.10 | 99.2% (97.9-99.9) |

The threshold does not drive it: at 40, 75 and 100 MW the share is 99.0%, 98.5% and 97.8%.

- **What VIIRS had there.** Of 1,275 pixel-days with a large fire after 15:00, **41% had no VIIRS
  detection within one pixel** (~4 km), from that day's passes to the next night's. For unrelated
  places it would be 63%.
- **What the forecast had there.** The forecast made the day before, trained only on VIIRS, had
  **42%** of these cells in its top 10% (a random pick gives 10%).
- **Same season, seen differently.** Day by day, GK2A's evening pixels follow the VIIRS count
  (Spearman 0.82). Nearly all fall between 25 October and 16 November.

## The first run was wrong

The first run gave 90% after 15:00 but failed its own control: up to 2.9 false pixels per image
instead of 0.1. Cloud edges looked like fires, mostly in the evening, and 5-8 October showed
hundreds of "fires" under cloud. The false pixels were about 6 K *colder* than their surroundings at
11.2 um, which a fire cannot cause. One rule was added: drop pixels more than 1 K colder than their
surroundings. It was chosen on the control days only, then the season was run once more.

The result does not depend on that rule: the first run, on cloudless days alone, gives 99.0% (98.3%
without the five test days).

## Limits

- **Large or clustered fires only.** Small fires are invisible at this view, at any hour, so this is
  the timing of large burning, not of all burning.
- **It shows when, not why.** Nothing here says farmers are avoiding satellites.
- **One season.** Whether the timing moved since 2021 needs the earlier years.
- "No VIIRS within 4 km" does not prove VIIRS missed a fire. No ground truth.
- MW values compare hours with each other; they are not comparable with VIIRS MW.
- South of 28.4 N is not covered.

Reproduce: `python -m parali.detect.geostationary_season --download` (~3.5 GB). Numbers:
`season.json`; one row per day: `season_days.csv`.
