# Smoke reaching Delhi: how much of Delhi's PM2.5 comes from the crop fires

The fire forecast says where fires are likely. The question most people actually care about is
the air: **how much of Delhi's pollution today comes from these fires, and what will the next few
days look like?** This part answers both, with a measured check.

Code: [`parali/smoke/`](../parali/smoke/) (`data.py` inputs, `model.py` model, evaluation, live).
Run: `uv run python -m parali smoke` (about 1 minute once the inputs are downloaded).

---

## 1. Data

| What | Source | Notes |
| --- | --- | --- |
| PM2.5 in Delhi, hourly | US Embassy reference monitor, New Delhi, via the OpenAQ archive on AWS (location 8118) | Public, no key. A day counts when at least 16 hours were measured. 84-92 of 92 season days per year, 2019-2025. Values reach the archive 3-4 days late. |
| Weather, hourly | Open-Meteo: ERA5 archive for past seasons, forecast API for the live season and the next 3 days | At Delhi and two upwind points (central Haryana, central Punjab): wind at 100 m, boundary-layer height, temperature, humidity, rain |
| Fires | The same NASA VIIRS points as the forecast | Each fire's distance and direction to Delhi |

Why wind at **100 m** and **boundary-layer height**: smoke travels above the surface, and the
boundary layer is the depth of air that pollution mixes into. On calm October nights it can be a
few hundred metres deep, which traps everything near the ground. That alone explains much of
Delhi's day-to-day swings.

---

## 2. Features

- **Weather on the day** at Delhi (wind vector, speed, boundary-layer mean and minimum,
  temperature, humidity, rain) and the **upwind wind the day before** at the Haryana and Punjab
  points (smoke takes about a day to arrive).
- **Day of the season.**
- **Smoke-weighted fires.** Each fire counts by how directly that day's wind blows from it towards
  Delhi: the cosine between the wind's direction and the direction from the fire to Delhi, floored
  at 0. A fire with the wind blowing straight at Delhi counts 1; a fire with the wind blowing away
  counts 0. These are summed over the **3 days before** the day being predicted, separately for
  three distance bands (under 200 km, 200-350 km, over 350 km), then log-transformed.

Only the 3 previous days' fires are used, never the same day's. That keeps the model usable as a
forecast: tomorrow's value needs only fires already seen.

---

## 3. The model

```
log PM2.5(day) = g(weather, day of season)  +  sum over bands of  beta_band * log(1 + smoke-weighted fires)
                 \_________ LightGBM _______/     \______________ linear, every beta >= 0 _____________/
```

- **Additive on the log scale**, so each part multiplies PM2.5: the fires add a percentage on top
  of what the weather would give.
- **beta >= 0** (more fires can only add smoke) is built in, not hoped for.
- **Backfitting** fits the two parts together: fit g to what the fires don't explain, fit the
  betas to what g doesn't explain, and repeat (4 rounds).
- **The fires' share** of a day's PM2.5 is a counterfactual: predict with the fires, predict with
  them set to zero, compare. `share = 1 - exp(-fire term)`.

Trained on 2019-2023, checked on 2024 and tested on 2025, like the fire model.

### Why the share is a range

Burning peaks in the same weeks every year, and so does the weather that traps pollution. The
model needs day of season to be accurate, but day of season then absorbs part of the fires'
*average* effect, and only the day-to-day variation is left for the fire term. So:

- **Low estimate:** the accurate model, with day of season. The fire coefficient is small
  (near band 0.028).
- **High estimate:** the same model without day of season, so the fires keep their seasonal
  effect. Its coefficients are larger (mid band 0.05), but it is less accurate overall.

The true share is most likely between the two. The dashboard always shows both, and never a
single number that looks more certain than it is.

### What did not work

A single LightGBM model with fire counts as ordinary features, even with monotone constraints,
was **worse than weather alone** on 2024 and 2025 (2024 MAE 43.1 vs 39.4 µg/m³ with day of season, 58.8 vs 44.7 without). VIIRS counts
fell about 10x from 2020-2021 to 2024-2025 (fewer daytime detections; see the forecast
limitations). Trees cannot extrapolate to counts they never saw, and they used the counts as a
stand-in for "which week of the season". The log-linear fire term extrapolates smoothly, which
is why it replaced that model.

---

## 4. Results

MAE = average error in µg/m³, on days with a measurement. "Smoky weeks" = 15 Oct to 20 Nov.

| Method | 2024 MAE | 2024 smoky weeks | 2025 MAE (test) | 2025 smoky weeks |
| --- | --- | --- | --- | --- |
| Season average for that week (2019-2023) | 45.5 | 70.6 | 34.7 | 49.0 |
| Weather only (same LightGBM, no fires) | 38.8 | 65.9 | 33.2 | 49.5 |
| **Weather + upwind fires (this model)** | **37.5** | **63.7** | **32.6** | **46.7** |
| Measured 4 days before (what is published by forecast time) | 51.1 | 52.8 | 44.8 | 61.5 |
| Measured the day before (not available in time; upper reference) | 36.2 | 51.5 | 27.2 | 36.5 |

Fires' share of Delhi's PM2.5 (model estimate):

| Season | Average, low-high | Smoky weeks, low-high |
| --- | --- | --- |
| 2024 | 7.5-13.9% | 7.7-14.7% |
| 2025 | 7.1-13.3% | 9.7-20.8% |

Reading it honestly:

- **Weather drives most of Delhi's pollution.** Weather alone gets most of the way; adding the
  fires improves every season and especially the smoky weeks (2025: 49.5 -> 46.7), but modestly.
  That matches the common finding that crop fires are a large share on some days and a smaller
  share over the season.
- **Better than anything available at forecast time.** Measurements reach the public archive 3-4
  days late, and the model beats "same as 4 days ago" by a wide margin. Yesterday's measurement
  would beat the model in 2025, but it is not available when the forecast is made.
- **Peaks are under-predicted.** On the worst days (250+ µg/m³) the model often says 170-200.
  Those days usually combine stagnant air, local sources and smoke, and 5 seasons of daily data
  are few examples of extremes.
- **One monitor.** A single reference station, not a city average. Adding CPCB stations would
  need an OpenAQ API key.

---

## 5. Where the smoke came from

For the selected day, the fire term is split across districts by each district's smoke-weighted
fires in the 3-day window and its band's coefficient (low and high variants averaged, so both
bands they rely on are represented). The dashboard lists the top 6 as shares **of the fire
smoke**, not of all PM2.5.

Far-away districts (over 350 km, such as Amritsar and Tarn Taran) get a coefficient of 0 in both
variants: their smoke is diluted by the time it reaches Delhi, so the data shows no measurable
effect even when they burn most. That is why the forecast's top burning districts and the smoke
list can differ.

---

## 6. Live season

Each live rebuild ([Live mode](LIVE.md)) also:

1. downloads the forecast-API weather from 15 September to 3 days after the latest satellite day;
2. assumes the fires on the 2 days after the latest satellite day continue at the last 3 days'
   average (the 3-day window for those forecast days needs them);
3. writes `data/live/smoke_<year>.parquet`: measured (where published), predicted, without fires,
   share low/high, districts, and a `forecast` flag on future days.

The **Delhi air** tab shows the selected day, the next 3 days with India's AQI band (CPCB:
Good <= 30, Satisfactory <= 60, Moderate <= 90, Poor <= 120, Very poor <= 250, Severe above), the
season chart (measured dots, model line, fire part shaded, India's 24-hour standard of 60 as a
dashed line), and the districts.

---

## 7. Interview questions this answers

- *How do you estimate a cause's contribution without an experiment?* A counterfactual from a
  model, plus an honest range because of confounding with seasonality.
- *Why not one big gradient-boosted model?* Distribution shift in the fire counts; trees can't
  extrapolate, an additive log-linear term can.
- *Is it useful if yesterday's measurement beats it?* Only data available at forecast time is a
  fair baseline; the measurement arrives 3-4 days late.
