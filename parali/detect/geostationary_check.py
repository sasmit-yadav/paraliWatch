"""Two checks on the season result (parali/detect/geostationary_season.py).

    python -m parali.detect.geostationary_check       # writes eval/geostationary/checks.json

1. Is the detector equally sharp at every hour? Fires of known power are added to real images on
   ordinary days, and the share it finds is counted by hour. If midday fires were harder to find,
   "evening" would only mean "easier to see".
2. Did the timing change between years? Difference in the share after 15:00, resampling whole days.
"""

from __future__ import annotations

import json
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, maximum_filter

from parali.detect import geostationary as g
from parali.detect import geostationary_season as gs

DAYS = ["1014", "1024", "1031", "1105", "1112", "1118"]
POWER_MW = (40, 55, 70, 85, 110)
PIXELS = 400
CHECK_SLOTS = [j for j, h in enumerate(gs.HOURS) if h < 18 and j % 3]  # two images an hour
_RING = np.array([(r, c) for r in range(-5, 6) for c in range(-5, 6) if max(abs(r), abs(c)) > 1]).T
_KELVIN = np.linspace(230, 420, 190_001)
_RADIANCE = g._radiance(_KELVIN)


def _ring_median(a, r, c):
    """g._background at chosen pixels only."""
    padded = np.pad(a, 5, constant_values=np.nan)
    v = np.sort(padded[r[:, None] + 5 + _RING[0], c[:, None] + 5 + _RING[1]], axis=1)
    n = np.isfinite(v).sum(1)
    return np.where(n >= 40, v[np.arange(len(r)), np.minimum(n // 2, v.shape[1] - 1)], np.nan)


def contrast_at(day, hm, r, c):
    """g.contrast(day, hm, COLDEST) at chosen pixels, and their 3.8 um temperature."""
    b38, b112 = (g.brightness_temperature(np.load(g.CROPS / f"{day}_{hm}_{ch}.npy"), ch) for ch in g.CAL)
    cloud = binary_dilation((b112 < np.nanpercentile(b112, 75) - 12) | (b112 < 270))
    b38, b112 = np.where(cloud, np.nan, b38), np.where(cloud, np.nan, b112)
    warmer = b112[r, c] - _ring_median(b112, r, c)
    out = b38[r, c] - _ring_median(b38, r, c) - warmer
    return np.where(warmer > gs.COLDEST, out, np.nan), b38[r, c]


def _found_on(day: str) -> list[tuple]:
    inside = g.study_pixels() != ""
    rows, cols = np.nonzero(inside)
    pick = np.random.default_rng(int(day)).choice(len(rows), PIXELS, replace=False)
    r, c = rows[pick], cols[pick]
    area = g.pixel_area_km2(inside.shape)[r, c] * 1e6
    around = pd.date_range(pd.Timestamp(day) - pd.Timedelta(days=gs.WINDOW), periods=2 * gs.WINDOW + 1)
    others = [d for d in around.strftime("%Y%m%d") if d != day]
    out = []
    for j in CHECK_SLOTS:
        hm = gs.SLOTS[j]
        have = [d for d in others if all((g.CROPS / f"{d}_{hm}_{ch}.npy").exists() for ch in g.CAL)]
        near = np.stack([contrast_at(d, hm, r, c)[0] for d in have])
        usual = np.where(np.isfinite(near).sum(0) >= gs.MIN_DAYS, np.nanmedian(near, axis=0), np.nan)
        now, kelvin = contrast_at(day, hm, r, c)
        for mw in POWER_MW:
            hot = np.interp(g._radiance(kelvin) + mw * 1e6 * 3.0e-9 / 5.67e-8 / area, _RADIANCE, _KELVIN)
            residual = now + (hot - kelvin) - usual
            power = (g._radiance(hot) - g._radiance(hot - residual)) * area * 5.67e-8 / 3.0e-9 * 1e-6
            seen = np.isfinite(power)
            out.append((int(gs.HOURS[j]), mw, int(seen.sum()), int((power[seen] > gs.THRESHOLD_MW).sum())))
    return out


def sensitivity(year: int) -> dict:
    with ThreadPoolExecutor(5) as pool:
        rows = [x for day in pool.map(_found_on, [f"{year}{d}" for d in DAYS]) for x in day]
    t = pd.DataFrame(rows, columns=["hour", "mw", "tried", "found"]).groupby(["mw", "hour"]).sum()
    share = (t["found"] / t["tried"]).round(3).unstack()
    return {int(mw): {int(h): float(v) for h, v in row.items()} for mw, row in share.iterrows()}


def by_day(year: int) -> tuple[np.ndarray, np.ndarray]:
    """Large-fire pixels and clear pixels per day, midday and evening, as in gs.run."""
    inside = g.study_pixels() != ""
    power, _ = gs.load_power(inside, year)
    n = len(gs.season_days(year))
    with np.errstate(invalid="ignore"):
        hot = power > gs.THRESHOLD_MW
    grid = np.zeros(inside.shape, bool)
    grid[inside] = hot[n:].any((0, 1))
    hot, clear = hot[:n] & ~maximum_filter(grid, 3)[inside], np.isfinite(power[:n])
    return tuple(np.stack([x[:, m].sum((1, 2)) for m in (gs.MIDDAY, gs.EVENING)], 1) for x in (hot, clear))


def share(hot, clear) -> float:
    midday, evening = hot.sum(0) / clear.sum(0)
    return evening / (midday + evening)


def year_change(a, b, n: int = 2000) -> list[float]:
    """Share after 15:00 in b minus a, with a 95% interval from resampling the days of both years."""
    rng = np.random.default_rng(0)

    def draw(x):
        ix = rng.integers(0, len(x[0]), len(x[0]))
        return share(x[0][ix], x[1][ix])

    diffs = [draw(b) - draw(a) for _ in range(n)]
    return [round(float(v), 3) for v in (share(*b) - share(*a), *np.nanpercentile(diffs, [2.5, 97.5]))]


def run() -> dict:
    warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN medians under cloud
    days = {y: by_day(y) for y in gs.YEARS}

    def without_top5(x):
        keep = np.argsort(-x[0].sum(1))[5:]
        return round(float(share(x[0][keep], x[1][keep])), 3)

    result = {
        "found_share_by_power_and_hour": {y: sensitivity(y) for y in gs.YEARS},
        "share_after_15_minus_2023": {y: year_change(days[2023], days[y]) for y in gs.YEARS if y != 2023},
        "share_after_15_without_5_biggest_days": {y: without_top5(x) for y, x in days.items()},
    }
    (g.OUT / "checks.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run()))
