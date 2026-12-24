"""Evening fires that VIIRS cannot see: a five-day test with the GK2A geostationary satellite.

VIIRS passes over Punjab around 13:30 and 02:00 local time. GK2A (Korea, 128.2 E) takes a picture
every 10 minutes, so it can see burning in between. NOAA hosts the data openly on AWS, no account:
https://registry.opendata.aws/noaa-gk2a-pds/

A full-disk file is ~29 MB, but Punjab and Haryana north of 28.4 N sit in its first HDF5 chunk, so
one ranged request of ~1 MB per image is enough.

Detection. A fire warms the 3.8 um band far more than the 11.2 um band. For each pixel:
  residual = (3.8 um minus its surroundings) - (11.2 um minus its surroundings)
             - the median of the same quantity at the same clock time on the other days
The residual is turned into fire radiative power (MW), because the same fire looks weaker in kelvin
over hot midday ground than over cooler evening ground; in MW every hour is judged alike. The
threshold is set on two control days with almost no crop burning, never on the test days.

    python -m parali.detect.geostationary --download    # ~700 MB, then writes eval/geostationary/
    python -m parali.detect.geostationary               # from the cached crops

An experiment only: the forecast, the live site and the demo data do not use it.
"""

from __future__ import annotations

import argparse
import json
import logging
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from scipy.ndimage import binary_dilation, label, maximum_filter

from parali import config

log = logging.getLogger(__name__)
OUT = config.EVAL_DIR / "geostationary"
CROPS = config.RAW_DIR / "gk2a"

# Five consecutive November days with the most VIIRS detections, and two days outside the burning
# season (one on each side), all chosen from VIIRS counts before any GK2A image was opened.
# The December day was first 13 Dec; it turned out to be under thick cloud (tops near -35 C) and was
# replaced by the clear December day with the fewest VIIRS fires, picked without running the detector.
TEST_DAYS = ["20251107", "20251108", "20251109", "20251110", "20251111"]
CONTROL_DAYS = ["20250920", "20251204"]
SLOTS = [f"{m // 60:02d}{m % 60:02d}" for m in range(6 * 60 + 30, 14 * 60 + 31, 10)]  # UTC; 12:00-20:00 IST
IST = pd.Timedelta(hours=5, minutes=30)

URL = "https://noaa-gk2a-pds.s3.amazonaws.com/AMI/L1B/FD/{ym}/{d}/{h}/gk2a_ami_le1b_{ch}_fd020ge_{day}{hm}.nc"
CHUNK = 1375  # the 5500 x 5500 image is stored in 1375 x 1375 chunks
FIRST_READ = {"sw038": 900_000, "ir112": 1_000_000}  # bytes that usually hold the first chunk
ROW0, COL0, COL1 = 1160, 610, 880  # crop inside the first chunk

# Calibration constants from the file headers: radiance = gain * count + offset, then Planck, then
# the effective-to-brightness temperature polynomial.
CAL = {
    "sw038": {
        "um": 3.8,
        "gain": -0.00108296517282724,
        "offset": 17.699987411499,
        "c": (-0.447843939824124, 1.00065568090389, -6.33824089912448e-08),
    },
    "ir112": {
        "um": 11.2,
        "gain": -0.0216744858771562,
        "offset": 176.713439941406,
        "c": (-0.249111718496148, 1.00121166873756, -1.13167964011665e-06),
    },
}

# CGMS geostationary projection of the 2 km full disk
_SUB, _CFAC, _OFF = np.deg2rad(128.2), 20425338.903339352, 2750.5
_H, _A, _B = 42164.0, 6378.137, 6356.7523


def to_pixel(lat, lon):
    """Latitude/longitude -> (row, col) in the crop, as floats."""
    la, lo = np.deg2rad(lat), np.deg2rad(lon) - _SUB
    c = np.arctan((_B / _A) ** 2 * np.tan(la))
    r = _B / np.sqrt(1 - (1 - (_B / _A) ** 2) * np.cos(c) ** 2)
    r1, r2, r3 = _H - r * np.cos(c) * np.cos(lo), -r * np.cos(c) * np.sin(lo), r * np.sin(c)
    x = np.rad2deg(np.arctan(-r2 / r1))
    y = np.rad2deg(np.arcsin(-r3 / np.sqrt(r1**2 + r2**2 + r3**2)))
    k = 2.0**-16 * _CFAC
    return _OFF + y * k - 1 - ROW0, _OFF + x * k - 1 - COL0


def to_latlon(row, col):
    """Inverse of to_pixel, at pixel centres."""
    k = 2.0**-16 * _CFAC
    x = np.deg2rad((np.asarray(col, float) + COL0 + 1 - _OFF) / k)
    y = np.deg2rad((np.asarray(row, float) + ROW0 + 1 - _OFF) / k)
    e = (_A / _B) ** 2
    a, d = np.cos(x) * np.cos(y) * _H, np.cos(y) ** 2 + e * np.sin(y) ** 2
    sn = (a - np.sqrt(a * a - d * (_H * _H - _A * _A))) / d
    s1, s2, s3 = _H - sn * np.cos(x) * np.cos(y), sn * np.sin(x) * np.cos(y), -sn * np.sin(y)
    return np.rad2deg(np.arctan(e * s3 / np.hypot(s1, s2))), np.rad2deg(np.arctan2(s2, s1) + _SUB)


def brightness_temperature(counts, channel: str):
    """Raw 16-bit pixels -> kelvin. The top two bits are quality flags; flagged pixels become NaN."""
    c = CAL[channel]
    good = (counts >> 14) == 0
    rad = np.where(good, c["gain"] * (counts & 0x3FFF) + c["offset"], np.nan) * 1e-5  # W/(m2 sr m-1)
    h, k, light, wn = 6.62606957e-34, 1.3806488e-23, 299792458.0, 1e6 / c["um"]
    rad = np.where(rad > 0, rad, np.nan)
    teff = h * light * wn / k / np.log(2 * h * light**2 * wn**3 / rad + 1)
    return c["c"][0] + c["c"][1] * teff + c["c"][2] * teff**2


def _crop_from_file_start(head: bytes, read) -> np.ndarray | None:
    """The crop from the first ~1 MB of a file. `read(a, b)` fetches further bytes if needed.

    Most files store gzip chunks and the first one is enough. About 1 in 40 is not compressed: its
    HDF5 header then holds "contiguous layout, offset, size", and the crop's rows are read directly.
    """
    size = (4 * CHUNK) ** 2 * 2
    at = head.find(struct.pack("<Q", size))
    while at >= 10:
        if head[at - 10 : at - 8] == b"\x03\x01":
            start = struct.unpack("<Q", head[at - 8 : at])[0] + ROW0 * 4 * CHUNK * 2
            raw = read(start, start + (CHUNK - ROW0) * 4 * CHUNK * 2)
            return np.frombuffer(raw, "<u2").reshape(CHUNK - ROW0, 4 * CHUNK)[:, COL0:COL1]
        at = head.find(struct.pack("<Q", size), at + 1)
    for p in range(51_600, 51_700):  # the first chunk starts here; find its zlib header
        if head[p : p + 1] == b"\x78":
            z = zlib.decompressobj()
            try:
                raw = z.decompress(head[p:])
            except zlib.error:
                continue
            if z.eof and len(raw) == CHUNK * CHUNK * 2:
                return np.frombuffer(raw, "<u2").reshape(CHUNK, CHUNK)[ROW0:, COL0:COL1]
    return None


def _fetch(session, day, hm, ch) -> str:
    out = CROPS / f"{day}_{hm}_{ch}.npy"
    if out.exists():
        return "cached"
    url = URL.format(ym=day[:6], d=day[6:], h=hm[:2], ch=ch, day=day, hm=hm)

    def read(a, b):
        r = session.get(url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=60)
        r.raise_for_status()
        return r.content

    for attempt in range(4):
        try:
            crop = _crop_from_file_start(read(0, FIRST_READ[ch] + attempt * 400_000), read)
        except requests.RequestException as e:
            if e.response is not None and e.response.status_code == 404:
                return "missing"
            time.sleep(1 + attempt)
            continue
        if crop is not None:
            np.save(out, crop)
            return "ok"
    return "failed"


def download() -> None:
    CROPS.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=12))
    jobs = [(d, h, c) for d in TEST_DAYS + CONTROL_DAYS for h in SLOTS for c in CAL]
    with ThreadPoolExecutor(10) as pool:
        log.info(
            "GK2A images: %s",
            pd.Series(list(pool.map(lambda j: _fetch(s, *j), jobs))).value_counts().to_dict(),
        )


def _background(a, size=11):
    """Median of the 11 x 11 neighbourhood without the inner 3 x 3 (NaN-aware)."""
    m = size // 2
    ring = np.ones((size, size), bool)
    ring[m - 1 : m + 2, m - 1 : m + 2] = False
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(a, m, constant_values=np.nan), (size, size))
    values = np.sort(windows[..., ring], axis=-1)  # NaNs sort to the end
    n = np.isfinite(values).sum(-1)
    mid = np.take_along_axis(values, np.maximum(n // 2, 0)[..., None].clip(max=values.shape[-1] - 1), -1)[
        ..., 0
    ]
    return np.where(n >= 40, mid, np.nan)  # too little clear land around: no answer


def contrast(day: str, hm: str, coldest: float | None = None):
    """3.8 um excess over the surroundings beyond the 11.2 um excess; NaN under cloud.

    `coldest` (K) also drops pixels colder than their surroundings by more than that at 11.2 um: a
    fire never cools the ground, but the edge of a cloud looks exactly like that."""
    paths = [CROPS / f"{day}_{hm}_{ch}.npy" for ch in CAL]
    if not all(p.exists() for p in paths):
        return None
    b38, b112 = (brightness_temperature(np.load(p), ch) for p, ch in zip(paths, CAL, strict=True))
    # Cold tops against the warm land of that moment, or simply too cold for the plains.
    cloud = (b112 < np.nanpercentile(b112, 75) - 12) | (b112 < 270)
    cloud = binary_dilation(cloud, iterations=1)
    b38, b112 = np.where(cloud, np.nan, b38), np.where(cloud, np.nan, b112)
    with np.errstate(all="ignore"):
        warmer = b112 - _background(b112)
        out = (b38 - _background(b38)) - warmer
        if coldest is not None:
            out = np.where(warmer > coldest, out, np.nan)
        return out.astype("float32")


def _contrast_job(job):
    return contrast(*job)


def residuals():
    """Array day x slot x row x col: contrast minus the other days' median at the same clock time."""
    from concurrent.futures import ProcessPoolExecutor

    days = TEST_DAYS + CONTROL_DAYS
    cache = CROPS / "contrast.npy"
    if cache.exists():
        cube = np.load(cache)
    else:
        jobs = [(d, h) for d in days for h in SLOTS]
        with ProcessPoolExecutor(6) as pool:
            frames = list(pool.map(_contrast_job, jobs, chunksize=8))
        shape = next(f.shape for f in frames if f is not None)
        cube = np.stack([np.full(shape, np.nan, "float32") if f is None else f for f in frames])
        cube = cube.reshape(len(days), len(SLOTS), *shape)
        np.save(cache, cube)
    out = np.empty_like(cube)
    with np.errstate(all="ignore"):
        import warnings

        warnings.simplefilter("ignore", RuntimeWarning)
        for i in range(len(days)):
            others = np.delete(cube, i, axis=0)
            base = np.nanmedian(others, axis=0)
            out[i] = np.where(np.isfinite(others).sum(0) >= 3, cube[i] - base, np.nan)
    return out


def study_pixels():
    """H3 cell of every crop pixel, or "" outside the Punjab-Haryana grid."""
    import h3

    from parali.pipeline import build

    cells = set(build.step_grid()["cell"])
    rows, cols = np.indices(np.load(next(CROPS.glob("*_sw038.npy"))).shape)
    lat, lon = to_latlon(rows, cols)
    ids = np.array(
        [h3.latlng_to_cell(a, b, config.H3_RES) for a, b in zip(lat.ravel(), lon.ravel(), strict=True)]
    )
    return np.where(np.isin(ids, list(cells)), ids, "").reshape(rows.shape)


def viirs(year: int = 2025) -> pd.DataFrame:
    """S-NPP and NOAA-20 detections of one season, with crop pixels and a UTC timestamp."""
    frames = []
    for sat, folder in (("S-NPP", "fires"), ("NOAA-20", "fires_noaa20")):
        f = pd.read_parquet(config.PROCESSED_DIR / folder / f"{year}.parquet")
        frames.append(f.assign(sat=sat))
    f = pd.concat(frames, ignore_index=True)
    f["acq_date"] = pd.to_datetime(f["acq_date"])
    f["utc"] = f["acq_date"] + pd.to_timedelta(f["acq_time"] // 100 * 60 + f["acq_time"] % 100, unit="min")
    row, col = to_pixel(f["latitude"].to_numpy(), f["longitude"].to_numpy())
    f["row"], f["col"] = np.rint(row).astype(int), np.rint(col).astype(int)
    return f


def _radiance(kelvin):
    """Planck radiance at 3.8 um, W m-2 sr-1 um-1."""
    h, k, light, w = 6.62606957e-34, 1.3806488e-23, 299792458.0, CAL["sw038"]["um"] * 1e-6
    return 2 * h * light**2 / w**5 / (np.exp(h * light / (w * k * kelvin)) - 1) * 1e-6


def pixel_area_km2(shape):
    lat, lon = to_latlon(*np.indices(shape))
    ky, kx = 111.2, 111.2 * np.cos(np.deg2rad(lat))
    (a, b), (c, d) = np.gradient(lat), np.gradient(lon)
    return np.abs(a * d - b * c) * ky * kx


def fire_power(res):
    """Fire radiative power per pixel (MW) by the mid-infrared radiance method (Wooster 2003).
    Approximate: at this slant view a fire's heat spreads over neighbouring pixels."""
    days = TEST_DAYS + CONTROL_DAYS
    area = pixel_area_km2(res.shape[2:]) * 1e6
    out = np.empty_like(res)
    for i, day in enumerate(days):
        for j, hm in enumerate(SLOTS):
            path = CROPS / f"{day}_{hm}_sw038.npy"
            if not path.exists():
                out[i, j] = np.nan
                continue
            t = brightness_temperature(np.load(path), "sw038")
            out[i, j] = (_radiance(t) - _radiance(t - res[i, j])) * area * 5.67e-8 / 3.0e-9 * 1e-6
    return out


HOURS = np.array([(int(s[:2]) * 60 + int(s[2:]) + 330) // 60 for s in SLOTS])  # IST


def ist(slot: str) -> str:
    return (pd.Timestamp(f"2025-01-01 {slot[:2]}:{slot[2:]}") + IST).strftime("%H:%M")


def pixels_per_image(hot):
    """Mean number of hot pixels per image for each local hour (day x slot x pixel input)."""
    return {int(h): round(float(hot[:, h == HOURS].sum(-1).mean()), 2) for h in np.unique(HOURS)}


def pick_threshold(control) -> int:
    """Lowest power (MW, steps of 5) with at most 0.1 false pixels per image in every hour of the
    control days (day x slot x pixel)."""
    for mw in range(20, 301, 5):
        if max(pixels_per_image(control > mw).values()) <= 0.1:
            return mw
    raise ValueError("control days too noisy for any threshold")


def viirs_agreement(power, fires, inside) -> dict:
    """GK2A power (highest of 3 x 3 pixels) where and when VIIRS saw daytime fires, by VIIRS power;
    `moved` repeats it 10 pixels to the side, where nothing should line up."""
    slot = np.array([int(s[:2]) * 60 + int(s[2:]) for s in SLOTS])
    rows = []
    for i, day in enumerate(TEST_DAYS):
        f = fires[(fires["acq_date"] == pd.Timestamp(day)) & (fires["daynight"] == "D")]
        for (_, r, c), g in f.groupby(["sat", "row", "col"]):
            if not (3 <= r < inside.shape[0] - 3 and 15 <= c < inside.shape[1] - 15 and inside[r, c]):
                continue
            j = np.abs(slot - (g["utc"].iloc[0].hour * 60 + g["utc"].iloc[0].minute)).argmin()
            box = [np.nanmax(power[i, j, r - 1 : r + 2, c - 1 + k : c + 2 + k]) for k in (0, 10)]
            rows.append((g["frp"].sum(), *box))
    t = pd.DataFrame(rows, columns=["viirs", "gk2a", "moved"]).dropna()
    bins = pd.cut(t["viirs"], [0, 10, 20, 40, 1e9], labels=["<10", "10-20", "20-40", "40+"])
    table = t.groupby(bins, observed=True).agg(
        n=("viirs", "size"), gk2a=("gk2a", "median"), moved=("moved", "median")
    )
    return table.round(1).to_dict("index")


def fire_events(hot, power, ids, fires, day_names) -> pd.DataFrame:
    """Hot pixels touching in space or time are one fire. Kept if seen in two or more images."""
    rows = []
    for i, day in enumerate(day_names):
        lab, count = label(hot[i], np.ones((3, 3, 3)))
        # That day's VIIRS passes and the following night's, both satellites.
        noon = pd.Timestamp(day)
        f = fires[fires["utc"].between(noon, noon + pd.Timedelta(hours=26))]
        ok = f["row"].between(0, ids.shape[0] - 1) & f["col"].between(0, ids.shape[1] - 1)
        seen = np.zeros(ids.shape, bool)
        seen[f.loc[ok, "row"], f.loc[ok, "col"]] = True
        seen = maximum_filter(seen, 3)  # one pixel (~4 km) of slack
        moved = [np.roll(seen, k, axis=1) for k in (-10, 10)]  # chance matches
        for e in range(1, count + 1):
            t, r, c = np.nonzero(lab == e)
            if np.unique(t).size < 2:
                continue
            p = int(np.argmax(power[i, t, r, c]))
            lat, lon = to_latlon(r[p], c[p])
            rows.append(
                {
                    "day": day,
                    "start_ist": ist(SLOTS[t.min()]),
                    "images": int(np.unique(t).size),
                    "peak_mw": round(float(power[i, t, r, c].max())),
                    "cell": str(ids[r[p], c[p]]),
                    "lat": round(float(lat), 3),
                    "lon": round(float(lon), 3),
                    "viirs_nearby": bool(seen[r, c].any()),
                    "viirs_by_chance": float(np.mean([m_[r, c].any() for m_ in moved])),
                }
            )
    return pd.DataFrame(rows)


def missed_places(hot, ids, fires) -> dict:
    """Pixels hot after 15:00 IST: how many had no VIIRS detection within one pixel (~4 km), from
    that afternoon's passes to the next night's? And did the forecast already rank their cells high?"""
    forecast = pd.read_parquet(config.DEMO_DIR / "forecast_2025.parquet", columns=["date", "cell", "prob"])
    forecast["date"] = pd.to_datetime(forecast["date"])
    total = none = 0
    chance, captured, cells_n = [], 0, 0
    for i, day in enumerate(TEST_DAYS):
        late = hot[i][HOURS >= 15].any(0)
        noon = pd.Timestamp(day)
        f = fires[fires["utc"].between(noon, noon + pd.Timedelta(hours=26))]
        f = f[f["row"].between(0, ids.shape[0] - 1) & f["col"].between(0, ids.shape[1] - 1)]
        seen = np.zeros(ids.shape, bool)
        seen[f["row"], f["col"]] = True
        seen = maximum_filter(seen, 3)
        total += int(late.sum())
        none += int((late & ~seen).sum())
        chance += [
            float((late & ~np.roll(seen, k, axis=a)).sum() / late.sum()) for k in (-10, 10) for a in (0, 1)
        ]
        cells = set(ids[late])
        prev = forecast[forecast["date"] == noon - pd.Timedelta(days=1)]  # made the day before
        top = set(prev.nlargest(max(1, round(len(prev) * 0.1)), "prob")["cell"])
        captured += len(cells & top)
        cells_n += len(cells)
    return {
        "late_pixels": total,
        "no_viirs_within_1px": none,
        "share": round(none / total, 2),
        "share_if_places_were_unrelated": round(float(np.mean(chance)), 2),
        "late_cells": cells_n,
        "in_forecast_top10pct_share": round(captured / cells_n, 2),
    }


def run() -> dict:
    res = residuals()
    ids = study_pixels()
    inside = ids != ""
    fires = viirs()
    n = len(TEST_DAYS)
    power = fire_power(res)
    mw = pick_threshold(power[n:][..., inside])
    with np.errstate(invalid="ignore"):
        hot = (power > mw) & inside
    # A place hot on a control day is a furnace, a kiln or bright ground, not a crop fire.
    hot[:n] &= ~maximum_filter(hot[n:].any((0, 1)), 3)
    events = fire_events(hot[:n], power[:n], ids, fires, TEST_DAYS)
    control = fire_events(hot[n:], power[n:], ids, fires, CONTROL_DAYS)
    late = events[events["start_ist"] >= "15:00"]
    day_fires = fires[fires["acq_date"].isin(pd.to_datetime(TEST_DAYS))]
    result = {
        "threshold_mw": mw,
        "clear_share": {
            d: round(float(np.isfinite(res[i])[:, inside].mean()), 2)
            for i, d in enumerate(TEST_DAYS + CONTROL_DAYS)
        },
        "hot_pixels_per_image_by_hour_ist": {
            "test": pixels_per_image(hot[:n][..., inside]),
            "control": pixels_per_image(hot[n:][..., inside]),
        },
        "viirs_agreement_mw": viirs_agreement(power, fires, inside),
        "fires": {
            "test_total": len(events),
            "per_test_day": round(len(events) / n, 1),
            "per_control_day": round(len(control) / len(CONTROL_DAYS), 1),
            "start_after_15_ist": len(late),
            "by_day": events["day"].value_counts().sort_index().to_dict(),
            "start_hour_ist": events["start_ist"].str[:2].value_counts().sort_index().to_dict(),
            "late_with_no_viirs_nearby": int((~late["viirs_nearby"]).sum()),
            "late_viirs_nearby_share": round(float(late["viirs_nearby"].mean()), 2),
            "late_viirs_nearby_share_by_chance": round(float(late["viirs_by_chance"].mean()), 2),
            "median_images": float(events["images"].median()),
        },
        "late_places": missed_places(hot[:n], ids, fires),
        "hot_pixel_power_mw_mean_image_by_hour": {
            int(h): round(float(np.where(hot[:n], power[:n], 0)[:, h == HOURS].sum((2, 3)).mean()))
            for h in np.unique(HOURS)
        },
        "viirs_day_pass_mean_mw": round(
            float(day_fires[day_fires["daynight"] == "D"].groupby(["sat", "acq_date"])["frp"].sum().mean())
        ),
        "viirs_same_days": {
            "detections": len(day_fires),
            "cells": int(day_fires.drop_duplicates(["acq_date", "cell"]).shape[0]),
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    events.to_csv(OUT / "events.csv", index=False)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    a = argparse.ArgumentParser()
    a.add_argument("--download", action="store_true", help="fetch the GK2A crops first (~700 MB)")
    if a.parse_args().download:
        download()
    print(json.dumps(run(), indent=1))
