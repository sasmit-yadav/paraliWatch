"""The five-day GK2A test (geostationary.py) repeated on the whole 2025 season.

Fixed before any season result was seen: every day from 1 Oct to 30 Nov, 14 control days (17-23 Sep
and 1-7 Dec, cloudy ones included), and the 55 MW threshold from the five-day test. The question:
how much large burning does GK2A see at 15:00-18:00 compared with 12:00-15:00 local time?

The first run failed its own control: cloud edges gave up to 2.9 false pixels per image. One rule was
added (COLDEST), chosen on the control days alone, and the season was run again.

    python -m parali.detect.geostationary_season --download   # ~3.5 GB, resumable
    python -m parali.detect.geostationary_season              # writes eval/geostationary/season.*

An experiment only: the forecast, the live site and the demo data do not use it.
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from scipy.ndimage import maximum_filter

from parali import config
from parali.detect import geostationary as g

log = logging.getLogger(__name__)


def _days(start, end):
    return [d.strftime("%Y%m%d") for d in pd.date_range(start, end)]


def season_days(year):
    return _days(f"{year}-10-01", f"{year}-11-30")


def control_days(year):
    return _days(f"{year}-09-17", f"{year}-09-23") + _days(f"{year}-12-01", f"{year}-12-07")


YEARS = [2023, 2024, 2025]  # the open archive starts in February 2023
SLOTS = g.SLOTS[::2]  # every 20 minutes, 12:00-20:00 IST
HOURS = g.HOURS[::2]
THRESHOLD_MW = 55
WINDOW = 7  # a pixel's normal value: the same clock time on the days up to a week either side
MIN_DAYS = 5
COLDEST = -1.0  # K at 11.2 um against the surroundings; colder is cloud, not fire
MIDDAY, EVENING = (HOURS >= 12) & (HOURS < 15), (HOURS >= 15) & (HOURS < 18)  # nine images each


def download(year: int) -> None:
    g.CROPS.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=20))
    jobs = [(d, h, c) for d in season_days(year) + control_days(year) for h in SLOTS for c in g.CAL]
    with ThreadPoolExecutor(16) as pool:
        states = list(pool.map(lambda j: g._fetch(s, *j), jobs))
    log.info("GK2A images: %s", pd.Series(states).value_counts().to_dict())


def _day(args):
    """Contrast, 3.8 um temperature and "not cloud" of one day (slot x study pixel)."""
    day, inside = args
    warnings.simplefilter("ignore", RuntimeWarning)
    out = np.full((3, len(SLOTS), int(inside.sum())), np.nan, "float32")
    for j, hm in enumerate(SLOTS):
        c = g.contrast(day, hm, COLDEST)
        if c is not None:
            out[2, j] = np.isfinite(g.contrast(day, hm)[inside])
            out[0, j] = c[inside]
            out[1, j] = g.brightness_temperature(np.load(g.CROPS / f"{day}_{hm}_sw038.npy"), "sw038")[inside]
    return out


def baseline(contrast, dates):
    """Median contrast at the same clock time on the other days within WINDOW days."""
    out = np.full_like(contrast, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i, d in enumerate(dates):
            gap = np.abs((dates - d).days.to_numpy())
            near = contrast[(gap <= WINDOW) & (gap > 0)]
            out[i] = np.where(np.isfinite(near).sum(0) >= MIN_DAYS, np.nanmedian(near, axis=0), np.nan)
    return out


def load_power(inside, year: int):
    """Fire power in MW, day x slot x study pixel (NaN under cloud), and each day's cloud-free share."""
    cache = g.CROPS / f"season_power_{year}.npz"
    days = season_days(year) + control_days(year)
    if cache.exists():
        z = np.load(cache)
        return z["power"], z["sky"]
    with ProcessPoolExecutor(6) as pool:
        both = np.stack(list(pool.map(_day, [(d, inside) for d in days], chunksize=2)))
    contrast, kelvin = both[:, 0], both[:, 1]
    residual = contrast - baseline(contrast, pd.DatetimeIndex(days))
    area = g.pixel_area_km2(inside.shape)[inside] * 1e6
    power = (g._radiance(kelvin) - g._radiance(kelvin - residual)) * area * 5.67e-8 / 3.0e-9 * 1e-6
    power, sky = power.astype("float32"), np.nan_to_num(both[:, 2]).mean((1, 2))
    np.savez(cache, power=power, sky=sky)
    return power, sky


def rate(hot, clear, hours):
    """Hot pixels per image if the whole study area were clear, by the given slot masks."""
    return float(hot[:, hours].sum() / clear[:, hours].sum() * hot.shape[-1])


def evening_share(hot, clear) -> np.ndarray:
    """Share of large-fire pixels in 15:00-18:00 against 12:00-18:00, equal clear exposure.
    Returns [estimate, 2.5%, 97.5%] from resampling whole days."""
    h = np.stack([hot[:, m].sum((1, 2)) for m in (MIDDAY, EVENING)], 1).astype(float)
    c = np.stack([clear[:, m].sum((1, 2)) for m in (MIDDAY, EVENING)], 1).astype(float)

    def share(ix):
        mid, eve = h[ix].sum(0) / c[ix].sum(0)
        return eve / (mid + eve)

    rng = np.random.default_rng(0)
    n = len(h)
    boot = [share(rng.integers(0, n, n)) for _ in range(2000)]
    return np.array([share(np.arange(n)), *np.nanpercentile(boot, [2.5, 97.5])])


def places(hot, ids, inside, fires, forecast, days) -> pd.DataFrame:
    """One row per day: study pixels with a large fire after 15:00, how many had VIIRS within one
    pixel from that day's passes to the next night's, and how many of their cells the previous
    day's forecast had in its top 10%."""
    rows = []
    for i, day in enumerate(days):
        late = np.zeros(inside.shape, bool)
        late[inside] = hot[i][HOURS >= 15].any(0)
        noon = pd.Timestamp(day)
        f = fires[fires["utc"].between(noon, noon + pd.Timedelta(hours=26))]
        f = f[f["row"].between(0, inside.shape[0] - 1) & f["col"].between(0, inside.shape[1] - 1)]
        seen = np.zeros(inside.shape, bool)
        seen[f["row"], f["col"]] = True
        seen = maximum_filter(seen, 3)
        cells = set(ids[late])
        prev = forecast[forecast["date"] == noon - pd.Timedelta(days=1)]
        top = set(prev.nlargest(round(len(prev) * 0.1), "prob")["cell"])
        moved = [(late & ~np.roll(seen, k, axis=a)).sum() for k in (-10, 10) for a in (0, 1)]
        rows.append(
            {
                "day": day,
                "viirs_detections": int((fires["acq_date"] == noon).sum()),
                "evening_pixels": int(late.sum()),
                "no_viirs": int((late & ~seen).sum()),
                "no_viirs_if_unrelated": float(np.mean(moved)),
                "evening_cells": len(cells),
                "cells_in_forecast_top10pct": len(cells & top) if len(prev) else None,
            }
        )
    return pd.DataFrame(rows)


def save_cells(hot, power, ids, inside, days, year) -> None:
    """Evening fires per H3 cell and day, for the forecast experiment (parali/forecast/evening.py)."""
    d, s, p = np.nonzero(hot & (HOURS >= 15)[None, :, None])
    t = pd.DataFrame(
        {"date": pd.to_datetime(np.array(days)[d]), "cell": ids[inside][p], "pixel": p, "mw": power[d, s, p]}
    )
    t = t.groupby(["date", "cell"]).agg(pixels=("pixel", "nunique"), mw=("mw", "max")).reset_index()
    out = config.PROCESSED_DIR / "fires_gk2a" / f"{year}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(out, index=False)


def run(year: int = 2025) -> dict:
    season = season_days(year)
    ids = g.study_pixels()
    inside = ids != ""
    power, sky = load_power(inside, year)
    clear = np.isfinite(power)
    n = len(season)
    grid = np.zeros(inside.shape, bool)

    def detect(mw):
        with np.errstate(invalid="ignore"):
            hot = power > mw
        grid[inside] = hot[n:].any((0, 1))  # hot on a control day: a furnace, a kiln, bright ground
        fixed = maximum_filter(grid, 3)[inside]
        return hot[:n] & ~fixed, hot[n:], int(fixed.sum())

    hot, false, masked = detect(THRESHOLD_MW)
    pilot = np.isin(season, g.TEST_DAYS)
    fires = g.viirs(year)
    forecast = pd.read_parquet(config.DEMO_DIR / "forecast_2025.parquet", columns=["date", "cell", "prob"])
    forecast["date"] = pd.to_datetime(forecast["date"])
    daily = places(hot, ids, inside, fires, forecast, season)
    save_cells(hot, power[:n], ids, inside, season, year)
    daily.insert(1, "cloud_free", sky[:n].round(2))
    daily["midday_hot"], daily["evening_hot"] = hot[:, MIDDAY].sum((1, 2)), hot[:, EVENING].sum((1, 2))

    def summary(mask):
        d = daily[mask]
        c = d.dropna(subset=["cells_in_forecast_top10pct"])  # the demo forecast covers 2025 only
        return {
            "days": int(mask.sum()),
            "midday_12_15": round(rate(hot[mask], clear[:n][mask], MIDDAY), 2),
            "evening_15_18": round(rate(hot[mask], clear[:n][mask], EVENING), 2),
            "evening_share": evening_share(hot[mask], clear[:n][mask]).round(3).tolist(),
            "evening_pixel_days": int(d["evening_pixels"].sum()),
            "no_viirs_share": round(float(d["no_viirs"].sum() / max(1, d["evening_pixels"].sum())), 3),
            "no_viirs_share_if_unrelated": round(
                float(d["no_viirs_if_unrelated"].sum() / max(1, d["evening_pixels"].sum())), 3
            ),
            "forecast_top10pct_share": round(
                float(c["cells_in_forecast_top10pct"].sum() / max(1, c["evening_cells"].sum())), 3
            )
            if len(c)
            else None,
        }

    month = np.array([d[4:6] for d in season])
    half = np.array([int(d[6:]) <= 15 for d in season])
    result = {
        "year": year,
        "threshold_mw": THRESHOLD_MW,
        "study_pixels": int(inside.sum()),
        "masked_control_hot_pixels": masked,
        "per_image_by_hour_ist": {
            name: {int(h): round(rate(x, c, h == HOURS), 3) for h in np.unique(HOURS)}
            for name, x, c in (("season", hot, clear[:n]), ("control", false, clear[n:]))
        },
        "clear_share_by_hour": {
            int(h): round(float(clear[:n][:, h == HOURS].mean()), 2) for h in np.unique(HOURS)
        },
        "all_61_days": summary(np.ones(n, bool)),
        "cloudless_days_only": summary(sky[:n] >= 0.98),
        "periods": {
            name: summary((month == m) & (half == first))
            for name, m, first in (
                ("1-15 Oct", "10", True),
                ("16-31 Oct", "10", False),
                ("1-15 Nov", "11", True),
                ("16-30 Nov", "11", False),
            )
        },
        "other_thresholds": {
            mw: {
                "evening_share": evening_share(h, clear[:n]).round(3).tolist(),
                "control_max_hour": round(max(rate(f, clear[n:], k == HOURS) for k in np.unique(HOURS)), 3),
            }
            for mw in (40, 75, 100)
            for h, f, _ in (detect(mw),)
        },
        "days_vs_viirs_spearman": round(
            float(daily["evening_pixels"].corr(daily["viirs_detections"], method="spearman")), 2
        ),
        "pixels_hot_on_10_or_more_days": int((hot.any(1).sum(0) >= 10).sum()),
    }
    if pilot.any():
        result["without_the_5_test_days"] = summary(~pilot)
        result["cloudless_days_without_the_5"] = summary((sky[:n] >= 0.98) & ~pilot)
    g.OUT.mkdir(parents=True, exist_ok=True)
    (g.OUT / f"season_{year}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    daily.to_csv(g.OUT / f"season_{year}_days.csv", index=False)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    a = argparse.ArgumentParser()
    a.add_argument("--download", action="store_true", help="fetch the GK2A crops first (~3.5 GB a year)")
    a.add_argument("--years", type=int, nargs="*", default=YEARS)
    args = a.parse_args()
    for y in args.years:
        if args.download:
            download(y)
        r = run(y)
        print(y, json.dumps(r["all_61_days"]))
