"""Can NOAA-20 stand in for S-NPP, without retraining? (S-NPP was switched off on 2 Nov 2026.)

The production model learned from S-NPP fire counts. NOAA-20 carries the same VIIRS sensor and passes
about 50 minutes later. This replays 2024 and 2025 as if S-NPP had stopped, and scores the saved
model on the fires the satellite in use then sees:

  S-NPP all season             what the model was built for
  S-NPP, NOAA-20 from 3 Nov    what live mode has in 2026
  NOAA-20 all season           what live mode has from 2027 (earlier seasons stay S-NPP)

2025 is the unseen season. 2024 was used for early stopping and calibration, so it is only a check
that the pattern repeats. Nothing is fitted here.

    python -m parali.forecast.standin      # writes eval/satellites/{standin.json,STANDIN.md}
"""

from __future__ import annotations

import json
from datetime import date

import joblib
import lightgbm as lgb
import pandas as pd

from parali import config
from parali.forecast.features import FEATURES, TARGET, build_panel
from parali.forecast.metrics import evaluate
from parali.forecast.satellites import step_noaa20
from parali.forecast.train import BASELINES, CALIBRATOR_PATH, MODEL_PATH
from parali.pipeline import build

OUT = config.EVAL_DIR / "satellites"
FEEDS = {
    "snpp": "S-NPP all season",
    "switch": "S-NPP, NOAA-20 from 3 Nov",
    "noaa20": "NOAA-20 all season",
}


def feed(snpp: pd.DataFrame, noaa: pd.DataFrame, year: int, kind: str) -> pd.DataFrame:
    """The season's fire points as live mode would have had them."""
    if kind == "snpp":
        return snpp
    if kind == "noaa20":
        return noaa
    last = date(year, config.SNPP_LAST_DAY.month, config.SNPP_LAST_DAY.day)
    day = lambda f: pd.to_datetime(f["acq_date"]).dt.date  # noqa: E731
    return pd.concat([snpp[day(snpp) <= last], noaa[day(noaa) > last]], ignore_index=True)


def score(panel: pd.DataFrame) -> dict:
    p = panel[panel[TARGET].notna()]
    booster, cal = lgb.Booster(model_file=str(MODEL_PATH)), joblib.load(CALIBRATOR_PATH)
    raw = booster.predict(p[FEATURES])
    p = p.assign(raw=raw, prob=cal.predict(raw), rule=BASELINES["neighbourhood_3d"](p).fillna(0))
    after = p[pd.to_datetime(p["date"]).dt.strftime("%m-%d") > config.SNPP_LAST_DAY.strftime("%m-%d")]
    return {
        part: {
            "model": evaluate(d, "raw"),
            "best_rule": evaluate(d, "rule"),
            "mean_forecast": float(d["prob"].mean()),
            "happened": float(d[TARGET].mean()),
        }
        for part, d in (("season", p), ("after", after))
    }


def run() -> dict:
    grid, weather = build.step_grid(), build.load_weather()
    results = {}
    for year in (2024, 2025):
        history = [y for y in config.YEARS if y < year]
        past, snpp, noaa = build.load_fires(history), build.load_fires([year]), step_noaa20([year])
        for kind in FEEDS:
            fires = pd.concat([past, feed(snpp, noaa, year, kind)], ignore_index=True)
            panel = build_panel(fires, weather, grid, years=[*history, year], only=year)
            results.setdefault(str(year), {})[kind] = score(panel)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "standin.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (OUT / "STANDIN.md").write_text(report(results), encoding="utf-8")
    return results


def report(r: dict) -> str:
    rows = []
    for year in ("2025", "2024"):
        for part, label in (("season", "whole season"), ("after", "from 3 Nov")):
            for kind, name in FEEDS.items():
                x = r[year][kind][part]
                m, b = x["model"], x["best_rule"]
                rows.append(
                    f"| {year}, {label} | {name} | {m['pr_auc']:.3f} | {b['pr_auc']:.3f} "
                    f"| {100 * m['fire_capture_top10pct']:.1f}% | {100 * b['fire_capture_top10pct']:.1f}% "
                    f"| {100 * x['mean_forecast']:.1f}% | {100 * x['happened']:.1f}% |"
                )
    table = "\n".join(rows)
    return f"""# Can NOAA-20 stand in for S-NPP?

S-NPP was switched off for good on 2 November 2026. This replays two finished seasons as if it had
stopped then, with the saved production model and no retraining. Each row is scored on the fires
its own satellite saw, so compare the model with the rule in the same row.

| Days | Fire data | PR-AUC | best rule | Caught, top 10% | best rule | Mean forecast | Happened |
| --- | --- | --- | --- | --- | --- | --- | --- |
{table}

2025 is the unseen season. 2024 was used for early stopping and calibration, so it only shows
whether the pattern repeats. Mean forecast and happened are shares of cell-days with a fire in the
next 3 days.

Code: `parali/forecast/standin.py`.
"""


if __name__ == "__main__":
    run()
    print((OUT / "STANDIN.md").read_text(encoding="utf-8"))
