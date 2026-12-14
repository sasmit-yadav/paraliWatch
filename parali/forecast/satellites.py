"""Does adding NOAA-20 fire detections help? A controlled comparison on the unseen 2025 season.

S-NPP passes over Punjab at ~13:30 local time; NOAA-20 follows about 50 minutes later. Burning
that starts after the first pass is seen only by the second, so the two together should describe
the season better. Three models, identical apart from the fire data, same LightGBM settings as
production, trained 2020-2023, early-stopped on 2024, scored on 2025:

  A  snpp        features from S-NPP,           target: S-NPP fire in the next 3 days (production)
  C  both->snpp  features from S-NPP + NOAA-20, target: S-NPP fire           (same target as A)
  B  both        features from S-NPP + NOAA-20, target: a fire seen by either satellite

A vs C answers "do the extra detections improve the forecast of the same thing?". B is the model
one would deploy if the answer is yes: it forecasts fires either satellite sees, which is closer to
the real number of burns. B's scores are on a different target, so they are reported separately.

    python -m parali.forecast.satellites          # writes eval/satellites/{results.json,RESULTS.md}
    python -m parali.forecast.satellites --save   # also trains model B for live mode -> models/noaa20/
                                                  # (then PARALI_SATELLITES=snpp,noaa20 in .env)
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from parali import config
from parali.forecast import train
from parali.forecast.features import FEATURES, TARGET, build_panel
from parali.forecast.metrics import evaluate
from parali.pipeline import build, firms

log = logging.getLogger(__name__)
OUT = config.EVAL_DIR / "satellites"


def noaa20_path(year: int):
    return config.PROCESSED_DIR / "fires_noaa20" / f"{year}.parquet"


def step_noaa20(years=config.YEARS) -> pd.DataFrame:
    cells = set(build.step_grid()["cell"])
    for year in years:
        out = noaa20_path(year)
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            firms.load_archive_year(year, cells, satellite="noaa20").to_parquet(out, index=False)
    return pd.concat([pd.read_parquet(noaa20_path(y)) for y in years], ignore_index=True)


def _params() -> dict:
    meta = json.loads((config.MODELS_DIR / "meta.json").read_text(encoding="utf-8"))
    return meta.get("params") or train.PARAMS


def _score(panel: pd.DataFrame, params: dict, name: str) -> dict:
    tr, va, te = train.split(panel)
    booster = train.fit(tr, va, params)
    te = te.assign(score=booster.predict(te[FEATURES], num_iteration=booster.best_iteration))
    out = {"model": evaluate(te, "score"), "best_iteration": int(booster.best_iteration), "_test": te}
    for rule, f in train.BASELINES.items():
        if rule == "neighbourhood_3d":
            out["best_rule"] = evaluate(te.assign(rule=f(te)), "rule")
    log.info(
        "%s: PR-AUC %.3f, capture@10%% %.3f",
        name,
        out["model"]["pr_auc"],
        out["model"]["fire_capture_top10pct"],
    )
    return out


def run() -> dict:
    grid = build.step_grid()
    weather = build.load_weather()
    snpp = build.load_fires()
    noaa = step_noaa20()
    both = pd.concat([snpp, noaa], ignore_index=True)

    per_year = (
        pd.DataFrame(
            {
                "snpp": snpp.groupby(pd.to_datetime(snpp["acq_date"]).dt.year).size(),
                "noaa20": noaa.groupby(pd.to_datetime(noaa["acq_date"]).dt.year).size(),
            }
        )
        .fillna(0)
        .astype(int)
    )

    params = _params()
    panel_a = build_panel(snpp, weather, grid)
    panel_b = build_panel(both, weather, grid)
    # C: the combined features with A's target (rows line up: same years, cells and days)
    assert (
        panel_a[["year", "cell", "date"]].to_numpy() == panel_b[["year", "cell", "date"]].to_numpy()
    ).all()
    panel_c = panel_b.assign(
        fires_next3_count=panel_a["fires_next3_count"].to_numpy(), **{TARGET: panel_a[TARGET].to_numpy()}
    )

    results = {
        "detections_per_season": {str(y): r for y, r in per_year.to_dict(orient="index").items()},
        "A_snpp": _score(panel_a, params, "A snpp"),
        "C_both_features_snpp_target": _score(panel_c, params, "C both->snpp"),
        "B_both": _score(panel_b, params, "B both"),
    }
    results["bootstrap_C_minus_A"] = paired_bootstrap(
        results["A_snpp"].pop("_test"), results["C_both_features_snpp_target"].pop("_test")
    )
    results["B_both"].pop("_test")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (OUT / "RESULTS.md").write_text(report(results), encoding="utf-8")
    return results


def paired_bootstrap(a: pd.DataFrame, c: pd.DataFrame, n: int = 1000, seed: int = 0) -> dict:
    """PR-AUC difference C - A with 95% interval, resampling whole days (rows within a day are
    correlated, so days are the independent units). Same rows and target in both frames."""
    days = a["date"].to_numpy()
    uniq = np.unique(days)
    idx_by_day = {d: np.flatnonzero(days == d) for d in uniq}
    y, sa, sc = a["fire_next3"].to_numpy(), a["score"].to_numpy(), c["score"].to_numpy()
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        rows = np.concatenate([idx_by_day[d] for d in rng.choice(uniq, len(uniq))])
        if y[rows].sum() == 0:
            continue
        diffs.append(average_precision_score(y[rows], sc[rows]) - average_precision_score(y[rows], sa[rows]))
    diffs = np.array(diffs)
    return {
        "mean": float(diffs.mean()),
        "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
        "share_positive": float((diffs > 0).mean()),
        "resamples": int(len(diffs)),
    }


def report(r: dict) -> str:
    a, c, b = r["A_snpp"], r["C_both_features_snpp_target"], r["B_both"]

    def row(name, x):
        m, rule = x["model"], x["best_rule"]
        pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731
        cells = [
            f"{m['pr_auc']:.3f}",
            f"{rule['pr_auc']:.3f}",
            pct(m["fire_capture_top10pct"]),
            pct(rule["fire_capture_top10pct"]),
            pct(m["precision_top10pct"]),
            pct(m["base_rate"]),
        ]
        return f"| {name} | " + " | ".join(cells) + " |"

    seasons = "\n".join(
        f"| {y} | {v['snpp']:,} | {v['noaa20']:,} | {v['noaa20'] / max(v['snpp'], 1):.2f} |"
        for y, v in r["detections_per_season"].items()
    )
    gain = c["model"]["pr_auc"] - a["model"]["pr_auc"]
    verdict = (
        "Adding NOAA-20 detections **improves** the forecast of the same S-NPP target"
        if gain > 0.005
        else "Adding NOAA-20 detections makes **no clear difference** to the S-NPP forecast"
        if gain > -0.005
        else "Adding NOAA-20 detections **hurts** the forecast of the same S-NPP target"
    )
    bs = r["bootstrap_C_minus_A"]
    lo, hi = bs["ci95"]
    sure = "the interval excludes zero" if lo > 0 or hi < 0 else "the interval includes zero"
    return f"""# NOAA-20 detections: do they help? (unseen 2025 season)

{verdict} (PR-AUC {a["model"]["pr_auc"]:.3f} -> {c["model"]["pr_auc"]:.3f}). Resampling the
test days 1,000 times, the gain is {bs["mean"]:+.3f} with a 95% interval of {lo:+.3f} to {hi:+.3f}
({sure}; C beats A in {100 * bs["share_positive"]:.0f}% of resamples).

| Model | PR-AUC | best rule | Fires caught, top 10% | best rule | Precision, top 10% | Base rate |
| --- | --- | --- | --- | --- | --- | --- |
{row("A: S-NPP only (production)", a)}
{row("C: S-NPP + NOAA-20 features, S-NPP target", c)}
{row("B: S-NPP + NOAA-20 features and target", b)}

A and C forecast the same thing and can be compared directly. B forecasts fires seen by either
satellite (a higher base rate), so compare it with its own best rule, not with A.

Fire detections in the study area per season (15 Sep - 15 Dec, after filtering):

| Season | S-NPP | NOAA-20 | ratio |
| --- | --- | --- | --- |
{seasons}

Same LightGBM settings as production; train 2020-2023, early stopping on 2024, scored once on
2025. Code: `parali/forecast/satellites.py`.
"""


def save_model() -> dict:
    """Train model B (both satellites, features and target) for live mode: early stopping and
    isotonic calibration on 2024, one score on 2025, saved to models/noaa20/."""
    import joblib
    from sklearn.isotonic import IsotonicRegression

    grid, weather = build.step_grid(), build.load_weather()
    both = pd.concat([build.load_fires(), step_noaa20()], ignore_index=True)
    panel = build_panel(both, weather, grid)
    tr, va, te = train.split(panel)
    params = _params()
    booster = train.fit(tr, va, params)
    cal = IsotonicRegression(out_of_bounds="clip").fit(
        booster.predict(va[FEATURES], num_iteration=booster.best_iteration), va[TARGET]
    )
    raw = booster.predict(te[FEATURES], num_iteration=booster.best_iteration)
    te = te.assign(raw=raw, prob=cal.predict(raw), rule=train.BASELINES["neighbourhood_3d"](te))
    meta = {
        "satellites": ["snpp", "noaa20"],
        "target": "a fire seen by S-NPP or NOAA-20 in the next 3 days",
        "params": params,
        "best_iteration": int(booster.best_iteration),
        "features": FEATURES,
        "test": evaluate(te, "raw"),
        "test_calibrated": evaluate(te, "prob", probabilistic=True),
        "best_rule": evaluate(te, "rule"),
    }
    d = config.NOAA20_MODEL_DIR
    d.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(d / "forecast.txt"), num_iteration=booster.best_iteration)
    joblib.dump(cal, d / "calibrator.joblib")
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log.info("saved %s: PR-AUC %.3f (rule %.3f)", d, meta["test"]["pr_auc"], meta["best_rule"]["pr_auc"])
    return meta


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if "--save" in sys.argv:
        save_model()
    else:
        run()
