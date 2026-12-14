"""Wheat-residue burning (April-May): does the paddy approach work for the second season?

Same grid, same 26 features, same LightGBM settings, applied to 1 Apr - 31 May instead of
15 Sep - 15 Dec. Train 2020-2023, early stopping and calibration on 2024, scored once on 2025.
Three things are compared on the 2025 wheat season:

  - a model trained on wheat seasons,
  - the production paddy model applied as it is (does it transfer?),
  - the best simple rule (fires in and around the area in the last 3 days).

Weather: NASA POWER (MERRA-2 based, daily, no key) at the same 0.5 degree points, because the
Open-Meteo archive used for paddy was rate-limited where this was built. POWER values are mapped
to the same column names; wind is converted from m/s to km/h.

    python -m parali.forecast.wheat     # writes eval/wheat/{results.json,RESULTS.md}, models/wheat/
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from datetime import date

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from parali import config
from parali.forecast import train
from parali.forecast.features import FEATURES, build_panel
from parali.forecast.metrics import evaluate
from parali.pipeline import build, firms, weather
from parali.pipeline.download import get

log = logging.getLogger(__name__)

WHEAT_START, WHEAT_END = (4, 1), (5, 31)
DIR = config.PROCESSED_DIR / "wheat"
OUT = config.EVAL_DIR / "wheat"
MODEL_DIR = config.MODELS_DIR / "wheat"
POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
POWER_VARS = {
    "T2M_MAX": "temperature_2m_max",
    "RH2M": "relative_humidity_2m_mean",
    "PRECTOTCORR": "precipitation_sum",
    "WS10M_MAX": "wind_speed_10m_max",
    "WD10M": "wind_direction_10m_dominant",
}


@contextmanager
def wheat_season():
    """Point every season-aware function at April-May for the duration of the block."""
    saved = config.SEASON_START, config.SEASON_END
    config.SEASON_START, config.SEASON_END = WHEAT_START, WHEAT_END
    try:
        yield
    finally:
        config.SEASON_START, config.SEASON_END = saved


def fires(years=config.YEARS, satellite: str = "snpp") -> pd.DataFrame:
    cells = set(build.step_grid()["cell"])
    parts = []
    with wheat_season():
        for year in years:
            path = DIR / f"fires_{satellite}" / f"{year}.parquet"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                firms.load_archive_year(year, cells, satellite=satellite).to_parquet(path, index=False)
            parts.append(pd.read_parquet(path))
    return pd.concat(parts, ignore_index=True)


def power_weather(years=config.YEARS) -> pd.DataFrame:
    """Daily weather at each 0.5 degree point for every wheat season, from NASA POWER."""
    path = DIR / "weather_power.parquet"
    if path.exists():
        return pd.read_parquet(path)
    pts = weather.weather_points(build.step_grid())[["wlat", "wlon"]].drop_duplicates()
    frames = []
    for p in pts.itertuples(index=False):
        params = {
            "parameters": ",".join(POWER_VARS),
            "community": "AG",
            "latitude": f"{p.wlat:.4f}",
            "longitude": f"{p.wlon:.4f}",
            "start": f"{years[0]}0401",
            "end": f"{years[-1]}0531",
            "format": "JSON",
        }
        data = get(POWER_URL, params=params).json()["properties"]["parameter"]
        df = pd.DataFrame({POWER_VARS[k]: pd.Series(v) for k, v in data.items()})
        df.index = pd.to_datetime(df.index, format="%Y%m%d")
        df = df.replace(-999.0, np.nan)
        df = df[df.index.month.isin([4, 5])]
        df["wind_speed_10m_max"] *= 3.6  # m/s -> km/h, as Open-Meteo reports it
        frames.append(df.rename_axis("date").reset_index().assign(wlat=p.wlat, wlon=p.wlon))
        time.sleep(0.5)
    out = pd.concat(frames, ignore_index=True)
    out["date"] = out["date"].dt.date
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    log.info("NASA POWER weather: %d point-days for %d points", len(out), len(pts))
    return out


def run() -> dict:
    grid = build.step_grid()
    w = power_weather()
    f = fires()
    with wheat_season():
        panel = build_panel(f, w, grid)
    tr, va, te = train.split(panel)
    params = (
        json.loads((config.MODELS_DIR / "meta.json").read_text(encoding="utf-8")).get("params")
        or train.PARAMS
    )
    params = {
        **params,
        "scale_pos_weight": float((tr["fire_next3"] == 0).sum() / max(1, tr["fire_next3"].sum())),
    }
    booster = train.fit(tr, va, params)
    raw_va = booster.predict(va[FEATURES], num_iteration=booster.best_iteration)
    cal = IsotonicRegression(out_of_bounds="clip").fit(raw_va, va["fire_next3"])
    paddy = lgb.Booster(model_file=str(config.MODELS_DIR / "forecast.txt"))
    te = te.assign(
        wheat=booster.predict(te[FEATURES], num_iteration=booster.best_iteration),
        paddy=paddy.predict(te[FEATURES]),
        rule=train.BASELINES["neighbourhood_3d"](te),
    )
    te = te.assign(wheat_cal=cal.predict(te["wheat"]))
    per_season = f.groupby(pd.to_datetime(f["acq_date"]).dt.year).size().astype(int).to_dict()
    paddy_fires = build.load_fires()
    paddy_per_season = paddy_fires.groupby(pd.to_datetime(paddy_fires["acq_date"]).dt.year).size().astype(int)
    results = {
        "window": [f"{WHEAT_START[0]:02d}-{WHEAT_START[1]:02d}", f"{WHEAT_END[0]:02d}-{WHEAT_END[1]:02d}"],
        "fires_per_season": {str(k): v for k, v in per_season.items()},
        "paddy_fires_per_season": {str(k): int(v) for k, v in paddy_per_season.items()},
        "wheat_model": evaluate(te, "wheat"),
        "wheat_model_calibrated": evaluate(te, "wheat_cal", probabilistic=True),
        "paddy_model_as_is": evaluate(te, "paddy"),
        "best_rule": evaluate(te, "rule"),
        "best_iteration": int(booster.best_iteration),
        "test_season": int(config.TEST_YEARS[0]),
        "trained_at": date.today().isoformat(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (OUT / "RESULTS.md").write_text(report(results), encoding="utf-8")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(MODEL_DIR / "forecast.txt"), num_iteration=booster.best_iteration)
    joblib.dump(cal, MODEL_DIR / "calibrator.joblib")
    return results


def report(r: dict) -> str:
    def row(name, m):
        return (
            f"| {name} | {m['pr_auc']:.3f} | {100 * m['fire_capture_top10pct']:.1f}% | "
            f"{100 * m['precision_top10pct']:.1f}% |"
        )

    paddy = r.get("paddy_fires_per_season", {})
    seasons = "\n".join(
        f"| {y} | {n:,} | {paddy.get(y, 0):,} | {n / max(paddy.get(y, 0), 1):.1f}x |"
        for y, n in r["fires_per_season"].items()
    )
    last = list(r["fires_per_season"])[-1]
    ratio = r["fires_per_season"][last] / max(paddy.get(last, 0), 1)
    w, p, b = r["wheat_model"], r["paddy_model_as_is"], r["best_rule"]
    return f"""# Wheat-residue season (1 Apr - 31 May): unseen {r["test_season"]} season

A model trained on wheat seasons scores PR-AUC {w["pr_auc"]:.3f} and catches
{100 * w["fire_capture_top10pct"]:.1f}% of the next 3 days' fires in the top 10% of areas, against
{b["pr_auc"]:.3f} and {100 * b["fire_capture_top10pct"]:.1f}% for the best simple rule. The paddy
model applied as it is scores {p["pr_auc"]:.3f}. Base rate: {100 * w["base_rate"]:.1f}% of
area-days have a fire in the next 3 days.

| Method | PR-AUC | Fires caught, top 10% | Precision, top 10% |
| --- | --- | --- | --- |
{row("Wheat model", w)}
{row("Paddy model, as it is", p)}
{row("Best simple rule", b)}

Calibrated on 2024 (isotonic): Brier {r["wheat_model_calibrated"]["brier"]:.4f}.

**The wheat season is now the bigger one.** Paddy-season detections fell about 16x from 2021 to
2025, but wheat-season detections did not: in {last} the satellite saw {ratio:.1f}x as many fires
in April-May as in 15 Sep - 15 Dec.

S-NPP fire detections in the study area:

| Year | Wheat (1 Apr - 31 May) | Paddy (15 Sep - 15 Dec) | Wheat / paddy |
| --- | --- | --- | --- |
{seasons}

Weather is NASA POWER here (Open-Meteo ERA5 for paddy). Train 2020-2023, early stopping and
calibration on 2024, scored once on 2025. The model is saved in `models/wheat/`; the dashboard does
not serve the wheat season yet. Code: `parali/forecast/wheat.py`.
"""


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run()
