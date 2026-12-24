# When do the large fires burn? GK2A over three seasons

**Between 2023 and 2024, large fires moved almost entirely past the daytime VIIRS passes.** VIIRS
passes at about 12:50-14:30 local time. The GK2A satellite takes a picture every 10 minutes, so it
shows the rest of the day. Of the large-fire pixels it saw between 12:00 and 18:00:

| Season (1 Oct - 30 Nov) | Seen after 15:00 (95% interval) | Cloudless days only |
| --- | --- | --- |
| 2023 | **76%** (71-81) | 79% (73-82) |
| 2024 | **99%** (98.2-99.8) | 99% (97.9-99.8) |
| 2025 | **99%** (97.4-99.7) | 99% (97.9-99.9) |

The change from 2023 is +23 points (18-29) in 2024 and +22 points (18-29) in 2025. The open archive
starts in February 2023, so earlier seasons cannot be checked this way.

![Large-fire pixels by hour in 2023, 2024 and 2025](../../docs/images/evening_fires.svg)

An experiment. The live forecast, the site and the demo data do not use it.

## What it means for the VIIRS counts

| Season | Large-fire pixels per GK2A image, 12:00-15:00 | 15:00-18:00 | S-NPP daytime detections, Oct-Nov | Evening places with no VIIRS detection within ~4 km (if unrelated) |
| --- | --- | --- | --- | --- |
| 2023 | 0.28 | 0.91 | 32,176 | 4% (31%) |
| 2024 | 0.01 | 1.34 | 9,663 | 17% (53%) |
| 2025 | 0.04 | 3.54 | 4,490 | 41% (63%) |

VIIRS daytime detections fell by 86% while the large evening fires GK2A sees went up about four
times. So the fall in VIIRS counts cannot be read as an equal fall in burning. It does not tell us
how much total burning changed: GK2A sees only the largest fires.

In 2025 the forecast made the day before, trained only on VIIRS, had 42% of the evening cells in its
top 10% (a random pick gives 10%).

## Why believe it

- **Control days.** The same detector on 14 days a year with little burning (17-23 Sep, 1-7 Dec)
  gives at most 0.08 false pixels per image in any hour.
- **Equally sharp at every hour.** Fires of known power were added to real images from all three
  years. At 55 MW it finds 48-52% in every hour from 12 to 17; at 70 MW at least 99%.
- **Not a few big days.** Without each year's five biggest days: 74%, 99%, 98%.
- **Not the threshold.** At 75 MW: 82%, 100%, 99%. At 100 MW: 77%, 100%, 98%. At 40 MW the gap is the
  same (74%, 97%, 99%), but the 2023 and 2024 controls are no longer clean.

## What was changed along the way

The 55 MW threshold was fixed before any full season was run. The first 2025 run failed its own
control: up to 2.9 false pixels per image. Cloud edges looked like fires. They were about 6 K
*colder* than their surroundings at 11.2 um, which a fire cannot cause, so pixels more than 1 K
colder are now dropped. That rule was chosen on the 2025 control days only, then used unchanged for
2023 and 2024. It does not make the result: without it, the cloudless days of 2025 also give 99%.

## Limits

- **Large or clustered fires only.** Small fires are invisible at this view, at any hour.
- **It shows when, not why.** Nothing here says farmers are avoiding satellites.
- **Three seasons**, and 2023 was cloudier (29 cloudless days, against 49 and 43).
- "No VIIRS within 4 km" does not prove VIIRS missed a fire. No ground truth.
- MW values compare hours with each other; they are not comparable with VIIRS MW.
- South of 28.4 N is not covered. 52 of the 3,750 image files of 2023 are missing from the archive
  (6 Oct, 28-29 Nov, 5 Dec), all on quiet days.

## Files

`season_<year>.json` and `season_<year>_days.csv` (one row per day), `checks.json` (sharpness by hour,
change between years). The first five-day test is in [RESULTS.md](RESULTS.md).

    python -m parali.detect.geostationary_season --download   # ~3.5 GB a year
    python -m parali.detect.geostationary_check
    python -m parali.detect.geostationary_chart
