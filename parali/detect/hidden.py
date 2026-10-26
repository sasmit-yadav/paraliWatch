"""Possible unreported burns: fields that look freshly burned on Sentinel-2 where VIIRS saw no fire.

VIIRS (the fire satellite behind the forecast) only sees a fire that is burning when it passes,
around 1:30 pm and 1:30 am. A field lit at 4 pm and out by 6 pm is never detected, but its char
stays visible for days. Sentinel-2 photographs the same ground every 2-5 days at 10-20 m.

What this module does, per 400 m block and pair of consecutive clear Sentinel-2 dates:

1. **Change features.** Freshly burned stubble turns dark in near-infrared and visible light
   (harvested straw turns pale, so the direction of change separates them). Per block: the share
   of 40 m pixels that newly went dark, and the change in NIR, brightness, the normalised burn
   ratio (NBR) and the mid-infrared burn index (MIRBI), with 10th/90th percentiles, plus their
   3 x 3 neighbourhood (VIIRS locations are only good to ~375 m).
2. **Positive-unlabeled learning.** Labels come free from VIIRS: blocks with a detection between
   the two dates are certain positives; the rest are *unlabeled* (mostly unburned, some burned
   but missed). A classifier trained "detected vs the rest" learns what a burn looks like and
   ranks every block by it.
3. **Candidates.** Blocks that score as high as the clearest detected burns (threshold: the
   score reached by the top 5% of VIIRS-detected blocks) but have no VIIRS detection within
   ~1 km are *possible unreported burns*, ranked by score.

What it cannot do (tested, see docs/HIDDEN_FIRES.md): tell a burn from a freshly ploughed field
with certainty, or turn the scores into a reliable count of missed fires (the Elkan-Noto
correction needs better-separated scores than these). Candidates are places to check, not proof.

Usage: python -m parali.detect.hidden train <scene_root>        # 2025 study areas
       python -m parali.detect.hidden apply <scene_root> 2026   # latest windows -> data/live
Scene folders: <scene_root>/<area>_<year>/<date>.npz from parali.detect.hidden.fetch.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from parali import config

log = logging.getLogger(__name__)

BLOCK = 10  # 40 m pixels per block side -> 400 m, about one VIIRS pixel (375 m)
RES = 40.0
BOX = 0.5  # degrees per study area
# Study areas (lower-left corner): the densest burning in 2025 in Punjab (Tarn Taran-Amritsar,
# Sangrur-Patiala) and in Haryana (Kaithal-Kurukshetra).
AREAS = {"tarntaran": (74.6, 31.0), "sangrur": (75.6, 30.0), "kaithal": (76.1, 29.5)}
INDICES = ("vis", "nir", "nbr", "mirbi", "swir2")
# a pixel "newly went dark": NIR fell by > 0.05 to below 0.19 without getting brighter in visible
DARK_NIR, DARK_DROP = 0.19, -0.05
THRESHOLD_QUANTILE = 0.95  # a candidate must score like the top 5% of detected burns
NEAR_DEG = 0.012  # ~1.3 km: a candidate must be this far from any VIIRS detection in the window
MODEL_PATH = config.MODELS_DIR / "hidden_fires.txt"
META_PATH = config.MODELS_DIR / "hidden_fires.json"
OUT = config.EVAL_DIR / "hidden_fires"
# Sentinel-2 passes Punjab at ~11:15 IST (05:45 UTC): a burn "between two images" is a VIIRS
# detection after the first pass and up to the second.
PASS_UTC = pd.Timedelta(hours=5, minutes=45)
LGB_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 0,
}
ROUNDS = 300


# ------------------------------------------------------------------ images


def fetch(root: Path, area: str, year: int, start: str, end: str) -> list[str]:
    """Download clear Sentinel-2 composites of one study area at 40 m (skips dates already saved)."""
    from parali.detect import sentinel

    x0, y0 = AREAS[area]
    bbox = (x0, y0, x0 + BOX, y0 + BOX)
    grid = sentinel.Grid.for_bbox(bbox, res=RES)
    out = root / f"{area}_{year}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "origin.txt").write_text(f"{x0} {y0}")
    by_day = defaultdict(list)
    for item in sentinel.search(bbox, start, end, max_cloud=30, max_nodata=60):
        by_day[item.datetime.date().isoformat()].append(item)
    saved = []
    for day, items in sorted(by_day.items()):
        path = out / f"{day}.npz"
        if path.exists():
            saved.append(day)
            continue
        t0, img, ok = time.time(), None, None
        for item in items:  # the area spans two Sentinel-2 tiles: fill one from the other
            im, k = sentinel.read_scene(item, grid)
            if img is None:
                img, ok = im, k
            else:
                fill = k & ~ok
                img[:, fill], ok = im[:, fill], ok | k
        if ok.mean() < 0.6:  # mostly cloud or outside the swath
            continue
        np.savez_compressed(path, img=img.astype(np.float16), ok=ok)
        saved.append(day)
        log.info("%s %s: %.0f s, %.0f%% clear", area, day, time.time() - t0, 100 * ok.mean())
    return saved


# ------------------------------------------------------------------ features


def indices(img: np.ndarray) -> dict[str, np.ndarray]:
    blue, green, red, nir, swir1, swir2 = img
    return {
        "vis": (blue + green + red) / 3,
        "nir": nir,
        "nbr": (nir - swir2) / np.clip(nir + swir2, 1e-4, None),
        "mirbi": 10 * swir2 - 9.8 * swir1 + 2,  # Trigg & Flasse (2001): char vs soil and dry straw
        "swir2": swir2,
    }


def _blocks(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[0] // BLOCK, a.shape[1] // BLOCK
    return a[: h * BLOCK, : w * BLOCK].reshape(h, BLOCK, w, BLOCK).transpose(0, 2, 1, 3).reshape(h, w, -1)


def _neighbourhood(a: np.ndarray, fn) -> np.ndarray:
    from scipy.ndimage import maximum_filter, minimum_filter

    return (maximum_filter if fn == "max" else minimum_filter)(a, size=3, mode="nearest")


def new_dark(pre: dict, post: dict) -> np.ndarray:
    return (
        (post["nir"] < DARK_NIR)
        & (post["nir"] - pre["nir"] < DARK_DROP)
        & (post["vis"] <= pre["vis"] + 0.005)
    )


def pair_features(
    pre: np.ndarray, post: np.ndarray, ok: np.ndarray
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Block features for one date pair, and which blocks are usable (>= 90% clear in both)."""
    a, b = indices(pre), indices(post)
    feats = {"dark_share": _blocks(new_dark(a, b).astype(np.float32)).mean(2)}
    for name in INDICES:
        d = _blocks(b[name] - a[name])
        feats[f"d_{name}_mean"] = d.mean(2)
        feats[f"d_{name}_p10"] = np.percentile(d, 10, axis=2)
        feats[f"d_{name}_p90"] = np.percentile(d, 90, axis=2)
        feats[f"post_{name}"] = _blocks(b[name]).mean(2)
        feats[f"pre_{name}"] = _blocks(a[name]).mean(2)
    feats["nb_dark_share_max"] = _neighbourhood(feats["dark_share"], "max")
    feats["nb_d_mirbi_p90_max"] = _neighbourhood(feats["d_mirbi_p90"], "max")
    feats["nb_d_nir_p10_min"] = _neighbourhood(feats["d_nir_p10"], "min")
    usable = _blocks(ok.astype(np.float32)).mean(2) >= 0.9
    return feats, usable


def feature_columns(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c == "dark_share" or c.startswith(("d_", "post_", "pre_", "nb_"))]


# ------------------------------------------------------------------ tables


def _grid(area_dir: Path):
    from parali.detect import sentinel

    x0, y0 = map(float, (area_dir / "origin.txt").read_text().split())
    return sentinel.Grid.for_bbox((x0, y0, x0 + BOX, y0 + BOX), res=RES), (x0, y0)


def _scene(area_dir: Path, day: str) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(area_dir / f"{day}.npz")
    return z["img"].astype(np.float32), z["ok"]


def block_centres(grid, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    from rasterio.warp import transform

    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]]
    xs, ys = grid.transform * ((cols.ravel() + 0.5) * BLOCK, (rows.ravel() + 0.5) * BLOCK)
    lon, lat = transform(grid.crs, "EPSG:4326", list(xs), list(ys))
    return np.asarray(lat).reshape(shape), np.asarray(lon).reshape(shape)


def fire_times(fires: pd.DataFrame) -> pd.DataFrame:
    hhmm = fires["acq_time"].astype(int).astype(str).str.zfill(4)
    ts = (
        pd.to_datetime(fires["acq_date"].astype(str))
        + pd.to_timedelta(hhmm.str[:2].astype(int), unit="h")
        + pd.to_timedelta(hhmm.str[2:].astype(int), unit="m")
    )
    return fires.assign(ts=ts)


def area_table(area_dir: Path, fires: pd.DataFrame, pairs: int | None = None) -> pd.DataFrame:
    """One row per usable block per consecutive date pair (the last `pairs` pairs if given):
    features, block centre, and VIIRS detections in the block between the two images."""
    grid, (x0, y0) = _grid(area_dir)
    days = sorted(p.stem for p in area_dir.glob("*.npz"))
    if pairs:
        days = days[-(pairs + 1) :]
    f = fire_times(fires)
    f = f[f["longitude"].between(x0, x0 + BOX) & f["latitude"].between(y0, y0 + BOX)]
    rows, cols = grid.lonlat_to_rowcol(f["longitude"].to_numpy(), f["latitude"].to_numpy())
    f = f.assign(br=rows // BLOCK, bc=cols // BLOCK)
    parts, centres = [], None
    pre, ok_pre = _scene(area_dir, days[0])
    for d1, d2 in zip(days[:-1], days[1:], strict=True):
        post, ok_post = _scene(area_dir, d2)
        feats, usable = pair_features(pre, post, ok_pre & ok_post)
        if centres is None:
            centres = block_centres(grid, usable.shape)
        w = f[(f["ts"] > pd.Timestamp(d1) + PASS_UTC) & (f["ts"] <= pd.Timestamp(d2) + PASS_UTC)]
        inside = w["br"].between(0, usable.shape[0] - 1) & w["bc"].between(0, usable.shape[1] - 1)
        detected = np.zeros(usable.shape, np.int32)
        np.add.at(detected, (w.loc[inside, "br"].to_numpy(), w.loc[inside, "bc"].to_numpy()), 1)
        near = _neighbourhood(detected.astype(np.float32), "max") > 0  # any detection within 1 block
        df = pd.DataFrame({k: v[usable] for k, v in feats.items()})
        df["viirs"], df["viirs_near"] = detected[usable], near[usable]
        df["lat"], df["lon"] = centres[0][usable], centres[1][usable]
        df["area"], df["pre"], df["post"] = area_dir.name.rsplit("_", 1)[0], d1, d2
        parts.append(df)
        pre, ok_pre = post, ok_post
    return pd.concat(parts, ignore_index=True)


def _far_from_detections(t: pd.DataFrame, fires: pd.DataFrame) -> np.ndarray:
    """True where no VIIRS detection (anywhere, not just inside the area) lies within NEAR_DEG of
    the block during its window."""
    from scipy.spatial import cKDTree

    f = fire_times(fires)
    far = np.ones(len(t), bool)
    for (d1, d2), idx in t.groupby(["pre", "post"]).groups.items():
        w = f[(f["ts"] > pd.Timestamp(d1) + PASS_UTC) & (f["ts"] <= pd.Timestamp(d2) + PASS_UTC)]
        if w.empty:
            continue
        k = np.cos(np.deg2rad(30.5))  # degrees of longitude are shorter here
        tree = cKDTree(np.c_[w["latitude"], w["longitude"] * k])
        pts = np.c_[t.loc[idx, "lat"], t.loc[idx, "lon"] * k]
        dist, _ = tree.query(pts)
        far[t.index.get_indexer(idx)] = dist > NEAR_DEG
    return far


# ------------------------------------------------------------------ model


def fit(table: pd.DataFrame):
    import lightgbm as lgb

    cols = feature_columns(table)
    return lgb.train(LGB_PARAMS, lgb.Dataset(table[cols], (table["viirs"] > 0).astype(int)), ROUNDS), cols


def evaluate(table: pd.DataFrame) -> tuple[dict, pd.Series]:
    """Leave-one-area-out: train on the other areas, score this one (an area and its weeks the model
    never saw). Ranking quality against VIIRS, next to the single best hand-made signal."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    out, scores = {}, pd.Series(np.nan, index=table.index)
    for area in sorted(table["area"].unique()):
        test = table["area"] == area
        booster, cols = fit(table[~test])
        s = booster.predict(table.loc[test, cols])
        scores[test] = s
        y = (table.loc[test, "viirs"] > 0).to_numpy()
        out[area] = {
            "blocks": int(test.sum()),
            "detected_blocks": int(y.sum()),
            "auc": round(float(roc_auc_score(y, s)), 3),
            "auc_dark_share_only": round(float(roc_auc_score(y, table.loc[test, "dark_share"])), 3),
            "average_precision": round(float(average_precision_score(y, s)), 4),
            "base_rate": round(float(y.mean()), 4),
        }
    y = table["viirs"] > 0
    out["all"] = {"detected_blocks": int(y.sum()), "thresholds": {}}
    for q in (0.5, 0.75, 0.9, THRESHOLD_QUANTILE):
        threshold = float(np.quantile(scores[y], q))
        flagged = scores >= threshold
        out["all"]["thresholds"][str(q)] = {
            "threshold": threshold,
            "flagged_share_of_detected": round(float(flagged[y].mean()), 3),
            "flagged_share_of_undetected": round(float(flagged[~y].mean()), 4),
            "lift": round(float(flagged[y].mean() / max(flagged[~y].mean(), 1e-9)), 1),
        }
    out["all"]["threshold"] = out["all"]["thresholds"][str(THRESHOLD_QUANTILE)]["threshold"]
    return out, scores


def train(scene_root: Path, year: int = 2025) -> dict:
    from parali.pipeline import build

    fires = build.load_fires([year])
    areas = sorted(p for p in scene_root.iterdir() if p.is_dir() and p.name.endswith(f"_{year}"))
    table = pd.concat([area_table(a, fires) for a in areas], ignore_index=True)
    metrics, scores = evaluate(table)
    booster, cols = fit(table)
    booster.save_model(str(MODEL_PATH))
    meta = {"features": cols, "threshold": metrics["all"]["threshold"], "trained_on": [a.name for a in areas]}
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    table["score"] = scores  # out-of-area scores: each area scored by a model that never saw it
    table["candidate"] = (scores >= meta["threshold"]) & _far_from_detections(table, fires)
    by_window = table.groupby(["area", "pre", "post"]).agg(
        detected=("viirs", lambda v: int((v > 0).sum())), candidates=("candidate", "sum")
    )
    metrics["candidates_per_detected_block"] = round(
        float(by_window["candidates"].sum() / max(by_window["detected"].sum(), 1)), 2
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    by_window.reset_index().to_csv(OUT / f"windows_{year}.csv", index=False)
    export(table, config.DEMO_DIR, year)
    log.info("possible unreported burns: %s", json.dumps(metrics, indent=1))
    return metrics


def apply(scene_root: Path, year: int, fires: pd.DataFrame, pairs: int = 3) -> pd.DataFrame:
    """Candidates in the latest `pairs` windows of each study area for a season."""
    import lightgbm as lgb

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(MODEL_PATH))
    areas = sorted(p for p in scene_root.iterdir() if p.is_dir() and p.name.endswith(f"_{year}"))
    parts = [area_table(a, fires, pairs) for a in areas if len(list(a.glob("*.npz"))) >= 2]
    table = pd.concat(parts, ignore_index=True)
    table["score"] = booster.predict(table[meta["features"]])
    table["candidate"] = (table["score"] >= meta["threshold"]) & _far_from_detections(table, fires)
    return table


def export(table: pd.DataFrame, out_dir: Path, year: int) -> None:
    """What the dashboard reads: candidate blocks, and every window with its counts (also the
    windows with no candidates, so "nothing flagged" is not mistaken for "no images")."""
    cand = table[table["candidate"]][["area", "pre", "post", "lat", "lon", "score"]].copy()
    cand["lat"], cand["lon"], cand["score"] = (
        cand["lat"].round(5),
        cand["lon"].round(5),
        cand["score"].round(4),
    )
    cand.to_parquet(out_dir / f"unreported_{year}.parquet", index=False)
    windows = table.groupby(["area", "pre", "post"]).agg(
        detected=("viirs", lambda v: int((v > 0).sum())), candidates=("candidate", "sum")
    )
    windows.reset_index().to_parquet(out_dir / f"unreported_windows_{year}.parquet", index=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cmd = sys.argv[1]
    if cmd == "fetch":  # fetch <root> <area> <year> <start> <end>
        fetch(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6])
    elif cmd == "train":
        print(json.dumps(train(Path(sys.argv[2])), indent=2))
