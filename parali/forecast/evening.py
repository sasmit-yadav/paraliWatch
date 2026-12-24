"""Do GK2A's evening fires improve the forecast? Two questions, set before any score was seen.

1. Same target as today: does adding evening fires to the best model (S-NPP + NOAA-20 features,
   S-NPP target) forecast VIIRS fires better?
2. New target: a large evening fire (GK2A, after 15:00) in the cell in the next 3 days. How well does
   the VIIRS-only forecast find those, and does a model trained on them do better?

Trained up to 2023, early-stopped on 2024, scored once on 2025, production LightGBM settings. GK2A's
open archive starts in 2023, so the evening features are missing (NaN) for 2020-2022 and question 2
trains on 2023 alone. The two comparisons with rule_evening and rules_by_year were added after the
first run showed that rule ahead of the model; the rule itself was there from the start.

    python -m parali.detect.geostationary_season      # first: evening fires per cell and day
    python -m parali.forecast.evening                 # writes eval/evening/{results.json,RESULTS.md}

An experiment only: the live model does not change.
"""

from __future__ import annotations

import json
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd

from parali import config
from parali.forecast.features import FEATURES, TARGET, adjacency, build_panel, forward, group_rolling, rolling
from parali.forecast.metrics import evaluate
from parali.forecast.satellites import _params, paired_bootstrap, step_noaa20
from parali.pipeline import build

log = logging.getLogger(__name__)
OUT = config.EVAL_DIR / "evening"
GK2A_YEARS = (2023, 2024, 2025)
EVENING = ["eve_1d", "eve_3d", "eve_7d", "eve_ring1_3d", "eve_ring2_3d", "eve_district_3d"]


def evening_table(fires: pd.DataFrame, grid: pd.DataFrame, year: int) -> pd.DataFrame:
    """Cell x day features known at the end of day t, and the target over days t+1..t+3.
    GK2A was run from 1 October to 30 November only; days without a full window are left out."""
    cells = grid["cell"].tolist()
    days = pd.date_range(f"{year}-10-01", f"{year}-11-30")
    m = (
        fires.pivot_table(index="cell", columns="date", values="pixels", aggfunc="sum")
        .reindex(index=cells, columns=days)
        .fillna(0)
        .to_numpy(dtype=np.float32)
    )
    f3 = rolling(m, 3)
    cols = {
        "eve_1d": m,
        "eve_3d": f3,
        "eve_7d": rolling(m, 7),
        "eve_ring1_3d": adjacency(cells, 1) @ f3,
        "eve_ring2_3d": adjacency(cells, 2) @ f3,
        "eve_district_3d": group_rolling(f3, grid["district"].to_numpy()),
        "eve_next3_count": forward(m, config.HORIZON_DAYS),
    }
    keep = np.arange(2, len(days) - config.HORIZON_DAYS)
    out = {"cell": np.repeat(cells, len(keep)), "date": np.tile(days[keep].to_numpy(), len(cells))}
    return pd.DataFrame(out | {k: np.asarray(v, dtype=np.float32)[:, keep].ravel() for k, v in cols.items()})


def fit(panel, features, target, train_years, params):
    tr, va = (panel[panel["year"].isin(y)] for y in (train_years, config.VALID_YEARS))
    dtrain = lgb.Dataset(tr[features], tr[target])
    dvalid = lgb.Dataset(va[features], va[target], reference=dtrain)
    stop = [lgb.early_stopping(100, verbose=False)]
    booster = lgb.train(params, dtrain, num_boost_round=2000, valid_sets=[dvalid], callbacks=stop)
    test = panel[panel["year"].isin(config.TEST_YEARS)]
    return booster.predict(test[features], num_iteration=booster.best_iteration), int(booster.best_iteration)


def load_panel() -> pd.DataFrame:
    grid = build.step_grid()
    snpp = build.load_fires()
    both = pd.concat([snpp, step_noaa20()], ignore_index=True)
    weather = build.load_weather()
    panel = build_panel(both, weather, grid)
    only_snpp = build_panel(snpp, weather, grid)
    panel["fires_next3_count"], panel[TARGET] = (
        only_snpp["fires_next3_count"].to_numpy(),
        only_snpp[TARGET].to_numpy(),
    )
    eve = pd.concat(
        [
            evening_table(pd.read_parquet(config.PROCESSED_DIR / "fires_gk2a" / f"{y}.parquet"), grid, y)
            for y in GK2A_YEARS
        ]
    )
    panel["date"] = pd.to_datetime(panel["date"])
    return panel.merge(eve, on=["cell", "date"], how="left", validate="one_to_one")


def run() -> dict:
    params = _params()
    panel = load_panel()
    test = panel[panel["year"].isin(config.TEST_YEARS)].copy()
    result: dict = {}

    # 1. VIIRS fires in the next 3 days
    test["viirs"], n0 = fit(panel, FEATURES, TARGET, config.TRAIN_YEARS, params)
    test["viirs_eve"], n1 = fit(panel, FEATURES + EVENING, TARGET, config.TRAIN_YEARS, params)
    result["q1_viirs_target"] = {
        "without_evening": evaluate(test, "viirs") | {"trees": n0},
        "with_evening": evaluate(test, "viirs_eve") | {"trees": n1},
        "difference": paired_bootstrap(
            test.assign(score=test["viirs"]), test.assign(score=test["viirs_eve"])
        ),
    }

    # 2. Large evening fires in the next 3 days (days GK2A covers)
    eve = panel[panel["eve_next3_count"].notna()].copy()
    eve["fires_next3_count"] = eve["eve_next3_count"]
    eve[TARGET] = (eve["eve_next3_count"] > 0).astype(np.int8)
    t = eve[eve["year"].isin(config.TEST_YEARS)].join(test[["viirs"]])
    t["eve_viirs_features"], n2 = fit(eve, FEATURES, TARGET, [2023], params)
    t["eve_all_features"], n3 = fit(eve, FEATURES + EVENING, TARGET, [2023], params)
    rules = {
        "rule_viirs": lambda d: d["fires_3d"] + 0.5 * d["ring1_3d"],
        "rule_evening": lambda d: d["eve_3d"] + 0.5 * d["eve_ring1_3d"],
    }
    t = t.assign(**{name: rule(t) for name, rule in rules.items()})
    names = ["viirs", "rule_viirs", "rule_evening", "eve_viirs_features", "eve_all_features"]
    result["q2_evening_target"] = {k: evaluate(t, k) for k in names} | {
        "trees": [n2, n3],
        "all_features_minus_viirs_forecast": paired_bootstrap(
            t.assign(score=t["viirs"]), t.assign(score=t["eve_all_features"])
        ),
        "all_features_minus_viirs_features": paired_bootstrap(
            t.assign(score=t["eve_viirs_features"]), t.assign(score=t["eve_all_features"])
        ),
        "rule_evening_minus_viirs_forecast": paired_bootstrap(
            t.assign(score=t["viirs"]), t.assign(score=t["rule_evening"])
        ),
        "rule_evening_minus_all_features": paired_bootstrap(
            t.assign(score=t["eve_all_features"]), t.assign(score=t["rule_evening"])
        ),
        # The rules are not trained, so every season is a fair test of them.
        "rules_by_year": {
            int(y): {name: evaluate(d.assign(score=rule(d)), "score") for name, rule in rules.items()}
            for y, d in eve.groupby("year")
        },
        "positive_cell_days": {int(y): int(g[TARGET].sum()) for y, g in eve.groupby("year")},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(json.dumps(run(), indent=1))
