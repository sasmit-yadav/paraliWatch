"""Live mode: forecast the season that is happening now, from today's satellite data.

The model is the same one evaluated on 2025; nothing is retrained. Each refresh:

1. Fire points for this season so far from NASA FIRMS (VIIRS S-NPP near-real-time, the same
   sensor the model was trained on; with PARALI_SATELLITES=snpp,noaa20 also NOAA-20, scored by
   the model trained on both), in 5-day requests (the API's maximum). Needs a free key in
   FIRMS_MAP_KEY (.env). Requests for windows older than a week are cached on disk.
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

import io
import json
import logging
import os
import time
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from parali import config
from parali.pipeline import build, firms
from parali.pipeline.download import get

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
            if not text.startswith("latitude"):
                raise RuntimeError(f"FIRMS answered: {text[:200]}")
            if settled:
                path.write_text(text, encoding="utf-8")
        df = pd.read_csv(io.StringIO(text))
        if not df.empty:
            parts.append(firms.clean(df, cells, start, end))
    fires = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=firms.KEEP_COLS + ["cell"])
    # overlapping requests can repeat a detection
    return fires.drop_duplicates(["latitude", "longitude", "acq_date", "acq_time"]).reset_index(drop=True)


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
    fresh = _fetch_weather_range(points, start, end)
    out = fresh if cached is None or cached.empty else pd.concat([cached, fresh], ignore_index=True)
    out = out.drop_duplicates(["wlat", "wlon", "date"], keep="last").sort_values(["date", "wlat", "wlon"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    out[out["date"] <= settled_until].to_parquet(cache, index=False)
    return out.reset_index(drop=True)


def _fetch_weather_range(points: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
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
        payload = get(config.OPEN_METEO_FORECAST_URL, params=params).json()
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
    history = [y for y in config.YEARS if y < year]
    missing = [y for y in history if not (build.fires_path(y).exists() and build.weather_path(y).exists())]
    if missing:  # features use earlier seasons (e.g. a cell's fires last year)
        raise RuntimeError(f"Live mode needs seasons {missing}: run `python -m parali data` once first.")

    satellites = config.LIVE_SATELLITES
    fires_now = fetch_fires(year, cells, today)  # S-NPP: the map dots, smoke and unreported burns
    if fires_now.empty:
        raise RuntimeError(f"No fire data yet for the {year} season.")
    last_data = max(fires_now["acq_date"])  # NRT lags real time by a few hours
    model_dir = None
    features_now, history_fires = fires_now, build.load_fires(history)
    if "noaa20" in satellites:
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
    export.write_season(booster, panel, config.LIVE_DIR, year, features_now)
    for name in ("grid.parquet", "districts.geojson"):
        (config.LIVE_DIR / name).write_bytes((config.DEMO_DIR / name).read_bytes())
    meta = {
        "season": year,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "last_data_date": last_data.isoformat(),
        "last_complete_outcome": last_complete.isoformat(),
        "fire_points": int(len(features_now)),
        "source": "NASA FIRMS VIIRS "
        + (" + ".join({"snpp": "S-NPP", "noaa20": "NOAA-20"}[s] for s in satellites))
        + " NRT + Open-Meteo forecast API",
        "satellites": satellites,
        "metrics": metrics,
        "build_seconds": round(time.time() - t0, 1),
    }
    meta["smoke"] = _smoke(fires_now, last_data, grid, year)
    meta["unreported"] = _unreported(fires_now, year, today)
    (config.LIVE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("live %s rebuilt in %.0f s (%d days)", year, meta["build_seconds"], panel["date"].nunique())
    return meta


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
    needs rasterio and pystac-client; a failure never stops the fire forecast."""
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
    return datetime.now(timezone.utc) - built > timedelta(hours=config.LIVE_REFRESH_HOURS)
