"""Inputs for the smoke model: Delhi's measured PM2.5 and the weather that carries smoke.

PM2.5: the reference monitor at the US Embassy in New Delhi (location 8118 in the OpenAQ archive,
public on AWS, no key). Hourly values; a day counts if at least 16 hours were measured.
Weather: Open-Meteo hourly at Delhi and at two upwind points (central Haryana, central Punjab):
wind at 100 m (smoke travels above the surface), boundary-layer height (how deep the air that
dilutes pollution is), temperature, humidity and rain. ERA5 archive for past days, the forecast
API for recent and coming days.
"""

from __future__ import annotations

import gzip
import io
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
import pandas as pd

from parali import config
from parali.pipeline.download import get, split_for_forecast_api

log = logging.getLogger(__name__)

OPENAQ_FILE = (
    "https://openaq-data-archive.s3.amazonaws.com/records/csv.gz/"
    "locationid={loc}/year={d:%Y}/month={d:%m}/location-{loc}-{d:%Y%m%d}.csv.gz"
)
STATION = 8118  # US Embassy, New Delhi (reference-grade monitor)
DELHI = (28.6358, 77.2245)
# name -> (lat, lon): Delhi, and the two directions smoke arrives from in this season
POINTS = {"delhi": DELHI, "haryana": (29.6, 76.4), "punjab": (30.7, 75.4)}
HOURLY = [
    "wind_speed_100m",
    "wind_direction_100m",
    "boundary_layer_height",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
]
MIN_HOURS = 16
CACHE = config.RAW_DIR / "smoke"


def _pm_day(d: date) -> float | None:
    path = CACHE / "pm25" / f"{d.isoformat()}.csv"
    if path.exists():
        text = path.read_text(encoding="utf-8")
    else:
        url = OPENAQ_FILE.format(loc=STATION, d=d)
        try:
            raw = get(url, retries=3, timeout=60).content
        except Exception:  # missing file (station offline that day) -> no value
            return None
        text = gzip.decompress(raw).decode("utf-8")
        if d < date.today() - timedelta(days=10):  # recent days may still be filled in
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    df = pd.read_csv(io.StringIO(text))
    v = df.loc[df["parameter"] == "pm25", "value"]
    v = v[(v > 0) & (v < 1500)]  # -999 means missing; values above 1500 are sensor faults
    return float(v.mean()) if len(v) >= MIN_HOURS else None


def fetch_pm25(start: date, end: date) -> pd.Series:
    """Daily mean PM2.5 (µg/m³) at the reference monitor, start..end inclusive."""
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    with ThreadPoolExecutor(8) as pool:
        values = list(pool.map(_pm_day, days))
    s = pd.Series(values, index=pd.Index(days, name="date"), name="pm25", dtype=float)
    log.info("PM2.5 %s..%s: %d of %d days measured", start, end, s.notna().sum(), len(s))
    return s


def _daily(hourly: dict, prefix: str) -> pd.DataFrame:
    h = pd.DataFrame(hourly)
    h["date"] = pd.to_datetime(h["time"]).dt.date
    rad = np.deg2rad(h["wind_direction_100m"])
    # direction is where the wind comes FROM; u, v point where it goes (east, north)
    h["u"] = -h["wind_speed_100m"] * np.sin(rad)
    h["v"] = -h["wind_speed_100m"] * np.cos(rad)
    g = h.groupby("date")
    out = pd.DataFrame(
        {
            "u": g["u"].mean(),
            "v": g["v"].mean(),
            "wind": g["wind_speed_100m"].mean(),
            "blh_mean": g["boundary_layer_height"].mean(),
            "blh_min": g["boundary_layer_height"].min(),
            "temp": g["temperature_2m"].mean(),
            "rh": g["relative_humidity_2m"].mean(),
            "rain": g["precipitation"].sum(),
        }
    )
    return out.add_prefix(f"{prefix}_")


def fetch_weather(start: date, end: date, forecast: bool = False) -> pd.DataFrame:
    """Daily weather at the three points. forecast=False: ERA5 archive; True: forecast API (the last
    ~3 months plus the next days), with the archive for anything older."""
    if forecast:
        parts = [_weather_range(url, a, b) for url, a, b in split_for_forecast_api(start, end)]
        return pd.concat(parts)
    return _weather_range(config.OPEN_METEO_ARCHIVE_URL, start, end)


def _weather_range(url: str, start: date, end: date) -> pd.DataFrame:
    params = {
        "latitude": ",".join(str(p[0]) for p in POINTS.values()),
        "longitude": ",".join(str(p[1]) for p in POINTS.values()),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(HOURLY),
        "timezone": "Asia/Kolkata",
        "wind_speed_unit": "ms",
    }
    payload = get(url, params=params).json()
    payload = payload if isinstance(payload, list) else [payload]
    parts = [_daily(loc["hourly"], name) for name, loc in zip(POINTS, payload, strict=True)]
    out = pd.concat(parts, axis=1)
    out.index.name = "date"
    return out


def season_weather(year: int) -> pd.DataFrame:
    path = CACHE / f"weather_{year}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    start, end = config.season_bounds(year)
    w = fetch_weather(start - timedelta(days=5), end)
    path.parent.mkdir(parents=True, exist_ok=True)
    w.to_parquet(path)
    return w


def season_pm25(year: int) -> pd.Series:
    path = CACHE / f"pm25_{year}.parquet"
    if path.exists():
        return pd.read_parquet(path)["pm25"]
    start, end = config.season_bounds(year)
    s = fetch_pm25(start, end)
    path.parent.mkdir(parents=True, exist_ok=True)
    s.to_frame().to_parquet(path)
    return s
