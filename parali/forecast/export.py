"""Write the small, precomputed files that demo mode serves (committed to the repo)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from parali import config
from parali.forecast.train import explain
from parali.pipeline import build

DEMO_YEAR = config.TEST_YEARS[0]
FORECAST = config.DEMO_DIR / f"forecast_{DEMO_YEAR}.parquet"
FIRES = config.DEMO_DIR / f"fires_{DEMO_YEAR}.parquet"
GRID = config.DEMO_DIR / "grid.parquet"

# feature values shown next to each explanation in the dashboard
CONTEXT = ["fires_3d", "ring1_3d", "ring1_7d", "ring2_3d", "last_year_week", "rain_3d", "rh", "tmax"]


def run(booster, test: pd.DataFrame) -> None:
    write_season(booster, test, config.DEMO_DIR, DEMO_YEAR, build.load_fires([DEMO_YEAR]))
    build.step_grid()[["cell", "lat", "lon", "district", "state"]].to_parquet(GRID, index=False)


REASONS = [f"reason{k}{part}" for k in (1, 2, 3) for part in ("", "_shap")]
REASONS += [f"reason{k}_value" for k in (1, 2, 3)]


def _reasons(booster, test: pd.DataFrame) -> pd.DataFrame:
    """Top-3 reasons per row, with the value of each reason's feature, so the dashboard can say
    "12 fires nearby", not just "ring1_3d"."""
    reasons = explain(booster, test)
    values = test.reset_index(drop=True)
    for k in (1, 2, 3):
        names = reasons[f"reason{k}"].to_numpy()
        value = np.empty(len(values), dtype=np.float32)
        for name in np.unique(names):
            rows = names == name
            value[rows] = values[name].to_numpy(dtype=np.float32)[rows]
        reasons[f"reason{k}_value"] = value.round(2)
    return reasons.reset_index(drop=True)


def _reuse_reasons(booster, test: pd.DataFrame, previous: pd.DataFrame) -> pd.DataFrame:
    """Reasons for the rows that changed since the previous build of this season; the others keep
    theirs. A season is ~220,000 rows and explaining them takes minutes, but a rebuild a few hours
    later only changes the last days. Unchanged: same score and same shown feature values."""
    now = test[["date", "cell", "raw", *CONTEXT]].reset_index(drop=True)
    now["raw"] = now["raw"].round(4)
    now[CONTEXT] = now[CONTEXT].round(1)
    old = previous.assign(cell=previous["cell"].astype(str)).set_index(["date", "cell"])
    old = old.reindex(pd.MultiIndex.from_frame(now[["date", "cell"]]))
    shown = ["raw", *CONTEXT]
    same = np.isclose(
        now[shown].to_numpy(dtype=float), old[shown].to_numpy(dtype=float), atol=1e-5, equal_nan=True
    ).all(axis=1)
    same &= old["reason1"].notna().to_numpy()
    out = old[REASONS].reset_index(drop=True)
    for k in (1, 2, 3):
        out[f"reason{k}"] = out[f"reason{k}"].astype(object)
    if not same.all():
        fresh = _reasons(booster, test.reset_index(drop=True)[~same])
        for col in REASONS:
            out.loc[~same, col] = fresh[col].to_numpy()
    return out


def write_season(
    booster, test: pd.DataFrame, out_dir, year: int, fires: pd.DataFrame, previous: pd.DataFrame | None = None
) -> None:
    """forecast_<year>.parquet (probabilities + top-3 reasons per cell-day) and fires_<year>.parquet.
    previous: the last build of the same season by the same model, to reuse its reasons."""
    out_dir.mkdir(parents=True, exist_ok=True)
    reasons = _reasons(booster, test) if previous is None else _reuse_reasons(booster, test, previous)
    out = pd.concat(
        [
            test[["date", "cell"]].reset_index(drop=True),
            test[["prob", "raw"]].round(4).reset_index(drop=True),
            test[CONTEXT].round(1).reset_index(drop=True),
            test[["fires_next3_count"]].reset_index(drop=True),
            reasons,
        ],
        axis=1,
    )
    for col in ("cell", "reason1", "reason2", "reason3"):
        out[col] = out[col].astype("category")
    for col in ("reason1_shap", "reason2_shap", "reason3_shap"):
        out[col] = out[col].round(3)
    out.to_parquet(out_dir / f"forecast_{year}.parquet", index=False, compression="zstd")
    fires = fires[["latitude", "longitude", "acq_date", "acq_time", "frp", "daynight", "cell"]]
    fires.to_parquet(out_dir / f"fires_{year}.parquet", index=False, compression="zstd")


def from_saved_model() -> None:
    """Re-export demo files from the saved model without retraining."""
    import joblib
    import lightgbm as lgb

    from parali.forecast.features import FEATURES
    from parali.forecast.train import CALIBRATOR_PATH, MODEL_PATH

    booster = lgb.Booster(model_file=str(MODEL_PATH))
    calibrator = joblib.load(CALIBRATOR_PATH)
    panel = pd.read_parquet(config.PROCESSED_DIR / "panel.parquet")
    test = panel[panel["year"] == DEMO_YEAR].copy()
    test["raw"] = booster.predict(test[FEATURES])
    test["prob"] = calibrator.predict(test["raw"])
    run(booster, test)
