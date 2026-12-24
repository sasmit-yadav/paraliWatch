"""Live mode: forecast the season that is happening now, from today's satellite data.

The model is the same one evaluated on 2025; nothing is retrained. Each refresh:

1. Fire points for this season so far from NASA FIRMS (VIIRS near-real-time), in 5-day requests
   (the API's maximum). S-NPP, which the model was trained on, was switched off on 2 Nov 2026;
   NOAA-20, the same sensor about 50 minutes later, takes over from the next day
   (eval/satellites/STANDIN.md). Needs a free key in FIRMS_MAP_KEY (.env). Requests for windows
   older than a week are cached on disk.
2. Daily weather for the same days, plus the next three, from Open-Meteo's forecast API (free).
3. Features for every cell and day of the season so far, built with exactly the same code as
   training (last year's and earlier seasons come from the archive).
4. Probabilities, calibration and top-3 reasons with the saved model, written to data/live/.
5. **Live scoring:** for days whose 3-day outcome window has fully passed, the forecasts are
   scored against the fires that actually happened, so the season gets its own accuracy number
   as it goes, next to the best simple rule.

Usage: python -m parali live            (the dashboard also refreshes in the background)
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from parali import config
from parali.pipeline import build, firms
from parali.pipeline.download import get, redact, split_for_forecast_api

log = logging.getLogger(__name__)
WINDOW = 5  # days per FIRMS request (API maximum)


def current_season(today: date | None = None) -> int:
    """The season in progress, or the most recent one outside the burning months."""
    today = today or date.today()
    start, _ = config.season_bounds(today.year)
    return today.year if today >= start else today.year - 1


def windows(start: date, end: date, size: int = WINDOW) -> list[tuple[date, int]]:
    """(first day, number of days) requests covering start..end inclusive."""
    out, d = [], start
    while d <= end:
        days = min(size, (end - d).days + 1)
        out.append((d, days))
        d += timedelta(days=days)
    return out


def available() -> bool:
    return bool(os.environ.get("FIRMS_MAP_KEY"))


def fetch_fires(year: int, cells: set[str], today: date, satellite: str = "snpp") -> pd.DataFrame:
    """This season's fire points from the FIRMS NRT feed of one satellite (snpp or noaa20)."""
    source = config.NRT_SOURCES[satellite]
    key = os.environ.get("FIRMS_MAP_KEY")
    if not key:
        raise RuntimeError("Live mode needs FIRMS_MAP_KEY in .env (free key: NASA FIRMS 'MAP_KEY').")
    start, end = config.season_bounds(year)
    end = min(end, today)
    bbox = ",".join(str(v) for v in config.BBOX)
    cache = config.RAW_DIR / ("firms_live" if satellite == "snpp" else f"firms_live_{satellite}")
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for first, days in windows(start, end):
        path = cache / f"{first.isoformat()}_{days}.csv"
        settled = first + timedelta(days=days + 7) < today  # NRT files are final after a few days
        if settled and path.exists():
            text = path.read_text(encoding="utf-8")
        else:
            url = config.FIRMS_AREA_DATED_URL.format(
                key=key, source=source, bbox=bbox, days=days, start=first.isoformat()
            )
            text = get(url).text
            if settled and text.count("\n") < 2:
                # FIRMS moves months that have been reprocessed from the near-real-time feed (_NRT)
                # to the standard one (_SP); the old feed then answers with a header and no rows
                text = get(url.replace("_NRT/", "_SP/")).text
            if not text.startswith("latitude"):
                raise RuntimeError(f"FIRMS answered: {redact(text[:200])}")
            if settled:
                path.write_text(text, encoding="utf-8")
        df = pd.read_csv(io.StringIO(text))
        if not df.empty:
            parts.append(firms.clean(df, cells, start, end))
    fires = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=firms.KEEP_COLS + ["cell"])
    # overlapping requests can repeat a detection
    return fires.drop_duplicates(["latitude", "longitude", "acq_date", "acq_time"]).reset_index(drop=True)


def season_fires(year: int, cells: set[str], today: date) -> tuple[pd.DataFrame, list[str]]:
    """The season's fires from one satellite at a time: S-NPP up to its last day, NOAA-20 after it.
    Returns the points and the satellites used."""
    start, end = config.season_bounds(year)
    end, handover = min(end, today), config.SNPP_LAST_DAY
    parts, used = [], []
    if start <= handover:
        f = fetch_fires(year, cells, today, satellite="snpp")
        parts.append(f[pd.to_datetime(f["acq_date"]).dt.date <= handover])
        used.append("snpp")
    if end > handover:
        f = fetch_fires(year, cells, today, satellite="noaa20")
        parts.append(f[pd.to_datetime(f["acq_date"]).dt.date > handover])
        used.append("noaa20")
    return pd.concat(parts, ignore_index=True), used


def source_text(satellites: list[str], together: bool) -> str:
    names = {"snpp": "S-NPP", "noaa20": "NOAA-20"}
    if len(satellites) == 2 and not together:
        what = f"S-NPP to {config.SNPP_LAST_DAY:%d %b}, then NOAA-20"
    else:
        what = " + ".join(names[s] for s in satellites)
    return f"NASA FIRMS VIIRS {what}, NRT + Open-Meteo forecast API"


def past_seasons(year: int) -> list[int]:
    """Earlier seasons with data on disk: the training archive, and live seasons since then."""
    return [y for y in range(config.YEARS[0], year) if y in config.YEARS or build.fires_path(y).exists()]


def keep_season(year: int, fires: pd.DataFrame, weather: pd.DataFrame, today: date) -> None:
    """Once a season is over and settled, keep it as history: next year's features compare each
    cell with the year before."""
    if season_over(year, today) and year not in config.YEARS:
        for path, df in ((build.fires_path(year), fires), (build.weather_path(year), weather)):
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)


def season_over(year: int, today: date) -> bool:
    """A week after the last day: near-real-time data no longer changes by then."""
    return today > config.season_bounds(year)[1] + timedelta(days=7)


def fetch_weather(year: int, points: pd.DataFrame, today: date) -> pd.DataFrame:
    """Observed/analysed weather for the season so far plus the forecast for the next 3 days.

    Days more than a week old no longer change, so they are cached and only the recent days and
    the forecast are requested on each rebuild (one request per 50 points, not the whole season)."""
    start, end = config.season_bounds(year)
    end = min(end, today + timedelta(days=config.HORIZON_DAYS))
    cache = config.RAW_DIR / f"weather_live_{year}.parquet"
    settled_until = today - timedelta(days=7)
    cached = None
    if cache.exists():
        cached = pd.read_parquet(cache)
        cached["date"] = pd.to_datetime(cached["date"]).dt.date
        cached = cached[cached["date"] <= settled_until]
        if not cached.empty:
            start = max(start, max(cached["date"]) + timedelta(days=1))
    parts = [] if cached is None or cached.empty else [cached]
    parts += [_fetch_weather_range(points, a, b, url) for url, a, b in split_for_forecast_api(start, end)]
    out = pd.concat(parts, ignore_index=True)
    out = out.drop_duplicates(["wlat", "wlon", "date"], keep="last").sort_values(["date", "wlat", "wlon"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    out[out["date"] <= settled_until].to_parquet(cache, index=False)
    return out.reset_index(drop=True)


def _fetch_weather_range(points: pd.DataFrame, start: date, end: date, url: str) -> pd.DataFrame:
    uniq = points[["wlat", "wlon"]].drop_duplicates().reset_index(drop=True)
    frames = []
    for i in range(0, len(uniq), 50):
        batch = uniq.iloc[i : i + 50]
        params = {
            "latitude": ",".join(f"{v:.4f}" for v in batch["wlat"]),
            "longitude": ",".join(f"{v:.4f}" for v in batch["wlon"]),
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "daily": ",".join(config.WEATHER_DAILY_VARS),
            "timezone": "Asia/Kolkata",
        }
        payload = get(url, params=params).json()
        payload = payload if isinstance(payload, list) else [payload]
        for (wlat, wlon), loc in zip(batch[["wlat", "wlon"]].itertuples(index=False), payload, strict=True):
            daily = pd.DataFrame(loc["daily"])
            daily["wlat"], daily["wlon"] = wlat, wlon
            frames.append(daily)
        time.sleep(1.0)
    out = pd.concat(frames, ignore_index=True).rename(columns={"time": "date"})
    out["date"] = pd.to_datetime(out["date"]).dt.date
    return out


def score(frame: pd.DataFrame, last_complete: date) -> dict:
    """Accuracy on the days whose 3-day outcome is fully known, against the best simple rule."""
    from parali.forecast.metrics import evaluate
    from parali.forecast.train import BASELINES

    done = frame[frame["date"] <= last_complete]
    if done.empty or done["fire_next3"].sum() == 0:
        return {}
    done = done.assign(neighbourhood_3d=BASELINES["neighbourhood_3d"](done).fillna(0))
    return {
        "days_scored": int(done["date"].nunique()),
        "first_day": min(done["date"]).isoformat(),
        "last_day": last_complete.isoformat(),
        "model": evaluate(done, "raw"),
        "best_rule": evaluate(done, "neighbourhood_3d"),
    }


def refresh(today: date | None = None) -> dict:
    """Pull the latest data and rebuild the live season. Returns the live metadata."""
    import joblib
    import lightgbm as lgb

    from parali.forecast import export
    from parali.forecast.features import FEATURES, build_panel
    from parali.forecast.train import CALIBRATOR_PATH, MODEL_PATH
    from parali.pipeline.weather import weather_points

    today = today or date.today()
    year = current_season(today)
    grid = build.step_grid()
    cells = set(grid["cell"])
    t0 = time.time()
    history = past_seasons(year)
    missing = [y for y in history if not (build.fires_path(y).exists() and build.weather_path(y).exists())]
    if missing:  # features use earlier seasons (e.g. a cell's fires last year)
        raise RuntimeError(f"Live mode needs seasons {missing}: run `python -m parali data` once first.")

    # The two-satellite model needs S-NPP and NOAA-20 on the same days, so it ends with S-NPP too.
    together = "noaa20" in config.LIVE_SATELLITES and today <= config.SNPP_LAST_DAY
    fires_now, satellites = season_fires(year, cells, today)  # map dots, smoke, unreported burns
    if fires_now.empty:
        raise RuntimeError(f"No fire data yet for the {year} season.")
    last_data = max(fires_now["acq_date"])  # NRT lags real time by a few hours
    model_dir = None
    features_now, history_fires = fires_now, build.load_fires(history)
    if together:
        satellites = ["snpp", "noaa20"]
        # Two satellites: the features (and the outcomes it is scored on) count fires seen by either,
        # with the model trained the same way (models/noaa20/).
        from parali.forecast import satellites as sat

        model_dir = config.NOAA20_MODEL_DIR
        if not (model_dir / "forecast.txt").exists():
            raise RuntimeError(
                "PARALI_SATELLITES=snpp,noaa20 needs models/noaa20/: run "
                "`python -m parali.forecast.satellites --save` once."
            )
        noaa_now = fetch_fires(year, cells, today, satellite="noaa20")
        features_now = pd.concat([fires_now, noaa_now], ignore_index=True)
        history_fires = pd.concat([history_fires, sat.step_noaa20(history)], ignore_index=True)
        last_data = min(last_data, max(noaa_now["acq_date"])) if not noaa_now.empty else last_data
    weather_now = fetch_weather(year, weather_points(grid), last_data)
    log.info(
        "live %s: %d fire points up to %s, %d weather rows", year, len(fires_now), last_data, len(weather_now)
    )

    fires = pd.concat([history_fires, features_now], ignore_index=True)
    weather = pd.concat([build.load_weather(history), weather_now], ignore_index=True)
    panel = build_panel(fires, weather, grid, years=history + [year], only=year)
    panel = panel[panel["date"] <= pd.Timestamp(last_data)].reset_index(drop=True)
    if panel.empty:
        raise RuntimeError(f"The {year} season needs a week of data before its first forecast.")
    panel["date"] = pd.to_datetime(panel["date"]).dt.date

    booster = lgb.Booster(model_file=str(model_dir / "forecast.txt" if model_dir else MODEL_PATH))
    calibrator = joblib.load(model_dir / "calibrator.joblib" if model_dir else CALIBRATOR_PATH)
    panel["raw"] = booster.predict(panel[FEATURES])
    panel["prob"] = calibrator.predict(panel["raw"])

    # outcomes: complete only where all 3 following days are already in the data
    last_complete = last_data - timedelta(days=config.HORIZON_DAYS)
    metrics = score(panel, last_complete)
    panel.loc[panel["date"] > last_complete, "fires_next3_count"] = np.nan

    config.LIVE_DIR.mkdir(parents=True, exist_ok=True)
    model_id = hashlib.sha256(booster.model_to_string().encode()).hexdigest()[:12]
    old, old_file = meta() or {}, config.LIVE_DIR / f"forecast_{year}.parquet"
    reuse = old.get("model_id") == model_id and old.get("season") == year and old_file.exists()
    previous = pd.read_parquet(old_file) if reuse else None
    export.write_season(booster, panel, config.LIVE_DIR, year, features_now, previous)
    for name in ("grid.parquet", "districts.geojson"):
        (config.LIVE_DIR / name).write_bytes((config.DEMO_DIR / name).read_bytes())
    info = {
        "season": year,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "last_data_date": last_data.isoformat(),
        "last_complete_outcome": last_complete.isoformat(),
        "fire_points": int(len(features_now)),
        "source": source_text(satellites, together),
        "satellites": satellites,
        "model_id": model_id,
        "metrics": metrics,
        "build_seconds": round(time.time() - t0, 1),
    }
    info["smoke"] = _smoke(fires_now, last_data, grid, year)
    info["unreported"] = _unreported(fires_now, year, today)
    keep_season(year, fires_now, weather_now, today)
    (config.LIVE_DIR / "meta.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log.info("live %s rebuilt in %.0f s (%d days)", year, info["build_seconds"], panel["date"].nunique())
    return info


def _smoke(fires_now: pd.DataFrame, last_data: date, grid: pd.DataFrame, year: int) -> bool:
    """Delhi PM2.5 and the fires' share for the live season plus the next 3 days. Optional: a
    failure here (air-quality archive or weather down) never stops the fire forecast."""
    from parali.smoke import model as smoke

    try:
        series = smoke.live(fires_now, last_data, grid.set_index("cell"), year)
        series.to_parquet(config.LIVE_DIR / f"smoke_{year}.parquet", index=False)
        return True
    except Exception as exc:
        log.warning("live smoke update failed: %s", exc)
        return False


def _unreported(fires_now: pd.DataFrame, year: int, today: date) -> bool:
    """Possible unreported burns in the study areas from the newest Sentinel-2 images. Optional:
    needs rasterio and pystac-client; a failure never stops the fire forecast. Skipped where the
    layer is hidden (PARALI_RESEARCH_LAYERS=0): the images are the heaviest part of a rebuild."""
    if os.environ.get("PARALI_RESEARCH_LAYERS", "1") != "1":
        return False
    try:
        from parali.detect import hidden

        start = max(config.season_bounds(year)[0], today - timedelta(days=30)).isoformat()
        for area in hidden.AREAS:
            hidden.fetch(config.SENTINEL_DIR, area, year, start, today.isoformat())
        table = hidden.apply(config.SENTINEL_DIR, year, fires_now)
        hidden.export(table, config.LIVE_DIR, year)
        return True
    except Exception as exc:
        log.warning("live unreported-burns update failed: %s", exc)
        return False


def meta() -> dict | None:
    path = config.LIVE_DIR / "meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def stale() -> bool:
    m = meta()
    if not m:
        return True
    built = datetime.fromisoformat(m["built_at"])
    if m["season"] == current_season() and season_over(m["season"], built.date()):
        return False  # finished and settled: nothing new until the next season starts
    return datetime.now(timezone.utc) - built > timedelta(hours=config.LIVE_REFRESH_HOURS)


def refresh_in_child() -> None:
    """Rebuild in a separate process, so the memory it needs is given back when it ends (the web
    app runs on a small server). Raises with the last line of the error, without the key."""
    done = subprocess.run(
        [sys.executable, "-m", "parali", "live"],
        cwd=config.ROOT,
        capture_output=True,
        text=True,
        timeout=3600,
    )
    if done.returncode:
        lines = done.stderr.strip().splitlines()
        raise RuntimeError(redact(lines[-1]) if lines else f"live rebuild stopped ({done.returncode})")
