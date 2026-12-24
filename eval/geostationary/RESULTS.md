# Evening fires VIIRS does not see: a five-day GK2A test (7-11 November 2025)

**In these five days every large fire GK2A found began after 15:00 local time, and most between
16:00 and 17:00. The daytime VIIRS passes were over by about 14:30.** At equal fire power, GK2A found
almost nothing at 12:00-14:00 and nothing at all on two control days.

An experiment. The forecast, the live site and the demo data do not use it.

## Large fires by hour

Mean number of pixels above 55 MW per image (images every 10 minutes, 7,526 study pixels of ~12 km2):

| Local time (IST) | 12 | 13 | 14 | 15 | **16** | 17 | 18 | 19 | 20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7-11 Nov 2025 | 0.00 | 0.03 | 0.17 | 2.33 | **32.37** | 8.67 | 0.07 | 0.00 | 0.00 |
| Control days (20 Sep, 4 Dec) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

The control row is zero partly by design: the threshold is the lowest that leaves at most 0.1 false
pixels per image in every control hour. The finding is the test row at that same threshold.

- **84 fire clusters** seen in two or more images: 0 began before 15:00, 9 in the 15:00 hour, 66 in
  the 16:00 hour, 9 in the 17:00 hour. Control days: 0.
- **698 pixel-days** were hot after 15:00. **295 (42%) had no VIIRS detection within one pixel**
  (~4 km), from either satellite, that day or the next night. For unrelated places it would be 61%.
- The forecast made the day before, trained only on VIIRS, had **40%** of these evening cells in its
  top 10% (a random pick gives 10%).

## Is it real?

| Check | Result |
| --- | --- |
| Same places as VIIRS? | At the VIIRS pass, median GK2A power rises with VIIRS power: 2.8, 4.5, 7.1, 8.1 MW for <10, 10-20, 20-40, 40+ MW. Moved 10 pixels aside it stays at 1.6-1.8 |
| Only easier to see in the evening? | A fire adds fewer kelvin over hot midday ground, so fires are compared in MW, not kelvin |
| Furnaces and kilns? | Any place hot on a control day is removed, with its neighbours |
| Other evidence | iFOREST, using Meteosat SEVIRI, reports over 90% of large Punjab farm fires after 15:00 in 2024 and 2025 ([Tribune](https://www.tribuneindia.com/news/delhi/satellites-miss-majority-of-stubble-fires-delhi-air-pollution-underestimated-report)) |

## What it does not show

- **Not a fire count.** Only big or clustered burning passes 55 MW. GK2A reads far less power than
  VIIRS for the same place (about 8 MW where VIIRS sums to 40+), so MW here are for comparing hours,
  not for comparing with VIIRS. Small evening fires are missed.
- **Five days of one season**, picked because VIIRS saw the most fires. Not a trend across years.
- **"No VIIRS within 4 km" is not proof that VIIRS missed a fire**, and a VIIRS fire nearby may be a
  different one. No ground truth.
- Low evening sun can glint off wet fields. The control days show none, but they are only two days.
- South of 28.4 N (southern Haryana, about 1% of the season's VIIRS fires) is not covered.

## Changes made along the way

1. The December control day was first 13 December. It was under thick cloud, which fakes hot
   pixels, so it was replaced by the clear December day with the fewest VIIRS fires, chosen without
   running the detector.
2. The threshold was first in kelvin and later in MW, for the reason in the table above. The
   evening peak was there in both: at 11 K, 9.47 pixels per image in the 16:00 hour against 0.00 on
   the control days.

## Next

Done: the whole 2025 season, in [SEASON.md](SEASON.md). It confirms the timing and adds a cloud rule
this test did not need, because these five days were clear.

Reproduce: `python -m parali.detect.geostationary --download` (~700 MB). Data: GK2A AMI by KMA, on
AWS through NOAA Open Data. Every cluster: `events.csv`.
