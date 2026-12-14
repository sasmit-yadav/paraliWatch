"""Three more challengers to the production LightGBM, same split and rules as the model comparison:
choose on 2024 (validation), report 2025 (test) once, and only call a winner if a paired bootstrap
over test days keeps the gain above zero.

  1. LightGBM LambdaRank: learns to *rank* areas within each day (officers act on the top of the
     list), instead of predicting each area's probability on its own.
  2. CatBoost: ordered boosting, the one major gradient-boosting library not tried before.
  3. Random forest, which led narrowly on 2025 in the first comparison.

Each runs on S-NPP features (production) and on S-NPP + NOAA-20 features, always with the S-NPP
target, so every number in the table forecasts the same thing.

    python -m parali.forecast.challengers      # eval/challengers/{results.json,RESULTS.md}
"""

from __future__ import annotations

import json
import logging
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from parali import config
from parali.forecast import satellites, train
from parali.forecast.features import FEATURES, TARGET, build_panel
from parali.forecast.metrics import evaluate
from parali.pipeline import build

log = logging.getLogger(__name__)
OUT = config.EVAL_DIR / "challengers"


def _by_day(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["date", "cell"], kind="stable").reset_index(drop=True)


def lightgbm_prod(tr, va, params):
    b = train.fit(tr, va, params)
    return lambda d: b.predict(d[FEATURES], num_iteration=b.best_iteration)


def lambdarank(tr, va, params):
    tr, va = _by_day(tr), _by_day(va)
    p = {
        k: v
        for k, v in params.items()
        if k not in ("objective", "metric", "scale_pos_weight", "is_unbalance")
    } | {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [245],  # the top 10% of ~2,455 areas
        "lambdarank_truncation_level": 300,
    }
    dtr = lgb.Dataset(tr[FEATURES], tr[TARGET], group=tr.groupby("date", sort=False).size().to_numpy())
    dva = lgb.Dataset(
        va[FEATURES], va[TARGET], group=va.groupby("date", sort=False).size().to_numpy(), reference=dtr
    )
    b = lgb.train(p, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    return lambda d: b.predict(d[FEATURES], num_iteration=b.best_iteration)


def catboost(tr, va, params):
    from catboost import CatBoostClassifier

    pos = float((tr[TARGET] == 0).sum() / max(1, tr[TARGET].sum()))
    m = CatBoostClassifier(
        iterations=2000,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3,
        scale_pos_weight=pos,
        eval_metric="PRAUC",
        od_type="Iter",
        od_wait=100,
        random_seed=42,
        verbose=False,
        thread_count=-1,
    )
    m.fit(tr[FEATURES], tr[TARGET], eval_set=(va[FEATURES], va[TARGET]), use_best_model=True)
    return lambda d: m.predict_proba(d[FEATURES])[:, 1]


def random_forest(tr, va, params):
    from sklearn.ensemble import RandomForestClassifier

    m = RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=50,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    m.fit(tr[FEATURES].fillna(-1), tr[TARGET])
    return lambda d: m.predict_proba(d[FEATURES].fillna(-1))[:, 1]


MODELS = {
    "lightgbm": ("LightGBM (production settings)", lightgbm_prod),
    "lambdarank": ("LightGBM LambdaRank (ranks areas within each day)", lambdarank),
    "catboost": ("CatBoost (depth 6, class weight)", catboost),
    "random_forest": ("Random forest (200 trees, depth 14, balanced)", random_forest),
}


def run() -> dict:
    grid, weather = build.step_grid(), build.load_weather()
    snpp = build.load_fires()
    both = pd.concat([snpp, satellites.step_noaa20()], ignore_index=True)
    panel_a = build_panel(snpp, weather, grid)
    panel_b = build_panel(both, weather, grid)
    panel_c = panel_b.assign(
        fires_next3_count=panel_a["fires_next3_count"].to_numpy(), **{TARGET: panel_a[TARGET].to_numpy()}
    )
    params = satellites._params()
    rows, preds = [], {}
    for data_name, panel in (("S-NPP", panel_a), ("S-NPP + NOAA-20", panel_c)):
        tr, va, te = train.split(panel)
        for key, (label, make) in MODELS.items():
            t0 = time.time()
            predict = make(tr, va, params)
            v = evaluate(va.assign(s=predict(va)), "s")
            t = evaluate(te.assign(s=predict(te)), "s")
            preds[(data_name, key)] = te.assign(score=predict(te))[["date", "cell", TARGET, "score"]]
            rows.append(
                {
                    "data": data_name,
                    "model": key,
                    "label": label,
                    "valid_pr_auc": v["pr_auc"],
                    "valid_capture10": v["fire_capture_top10pct"],
                    "test_pr_auc": t["pr_auc"],
                    "test_capture10": t["fire_capture_top10pct"],
                    "test_precision10": t["precision_top10pct"],
                    "seconds": round(time.time() - t0, 1),
                }
            )
            log.info("%s / %s: valid %.3f test %.3f", data_name, key, v["pr_auc"], t["pr_auc"])

    table = pd.DataFrame(rows)
    # the honest pick: best on 2024 validation, then is its 2025 gain over production LightGBM real?
    best = table.sort_values("valid_pr_auc", ascending=False).iloc[0]
    base = preds[("S-NPP", "lightgbm")]
    chal = preds[(best["data"], best["model"])]
    a = base.rename(columns={"score": "score"})
    boot = satellites.paired_bootstrap(
        a.rename(columns={TARGET: "fire_next3"}), chal.rename(columns={TARGET: "fire_next3"})
    )
    results = {
        "table": rows,
        "picked_on_validation": {"data": best["data"], "model": best["model"]},
        "bootstrap_vs_production": boot,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (OUT / "RESULTS.md").write_text(report(table, best, boot), encoding="utf-8")
    return results


def report(table: pd.DataFrame, best: pd.Series, boot: dict) -> str:
    lines = "\n".join(
        f"| {r.data} | {r.label} | {r.valid_pr_auc:.3f} | {r.test_pr_auc:.3f} | "
        f"{100 * r.test_capture10:.1f}% | {100 * r.test_precision10:.1f}% |"
        for r in table.sort_values(["data", "valid_pr_auc"], ascending=[True, False]).itertuples()
    )
    lo, hi = boot["ci95"]
    verdict = "a real gain" if lo > 0 else "not a reliable gain"
    return f"""# Challengers to the production model (same split, S-NPP target)

Picked on the 2024 validation season: **{best["label"]}** on **{best["data"]}** data
(validation PR-AUC {best["valid_pr_auc"]:.3f}). On the unseen 2025 season it scores
{best["test_pr_auc"]:.3f} against 0.266 for production LightGBM on S-NPP; resampling the test days,
the difference is {boot["mean"]:+.3f} (95% interval {lo:+.3f} to {hi:+.3f}): {verdict}.

| Data | Model | PR-AUC 2024 (choose) | PR-AUC 2025 (test) | Fires caught, top 10% | Precision, top 10% |
| --- | --- | --- | --- | --- | --- |
{lines}

LambdaRank scores rank areas within a day and mean nothing across days, so its pooled PR-AUC is not
comparable; read its *fires caught in the top 10%*, a within-day measure.

Earlier comparison (7 families, Chronos-Bolt, an ensemble): `eval/model_comparison/`. Code:
`parali/forecast/challengers.py`.
"""


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    np.random.seed(0)
    run()
