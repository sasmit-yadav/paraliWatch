"""Smoke model: Delhi's daily PM2.5 from the weather plus the crop fires upwind, and the fires' share.

    log PM2.5(t) = g(weather on day t, day of season) + sum over distance bands b of
                   beta_b * log(1 + smoke-weighted fires in band b over days t-1..t-3)

- g is a small LightGBM model: weather explains most of the day-to-day change (stagnant, shallow
  air traps pollution; wind and rain clear it).
- The fire term is linear with beta >= 0 (more fires can only add smoke). "Smoke-weighted" counts
  each fire by how directly the wind blows from it towards Delhi (0 = away, 1 = straight at).
- The two parts are fitted together by backfitting: fit g to what the fires don't explain, fit
  the fire term to what g doesn't explain, repeat.
- **Fire share** of a day's PM2.5 = what the model predicts minus what it predicts with no fires,
  as a share: 1 - exp(-fire term).

Why a range: day of season is needed for accuracy, but burning also peaks in a fixed part of the
season, so the season curve absorbs part of the fires' average effect. The model WITH day of
season is accurate and gives a low estimate; the same model WITHOUT it gives a high estimate. The
truth is most likely between them, and the dashboard shows both.

Usage: python -m parali smoke   (train, evaluate, export the replay season)
"""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd

from parali import config
from parali.smoke import data

log = logging.getLogger(__name__)

TRAIN_YEARS = list(range(2019, 2024))  # same idea as the fire model: past seasons only
VALID_YEAR, TEST_YEAR = 2024, 2025
BANDS = {"near": (0, 200), "mid": (200, 350), "far": (350, 2000)}  # km from Delhi
FIRE_FEATURES = [f"fires_{b}" for b in BANDS]
WEATHER_FEATURES = [
    f"{p}_{v}" for p in ("delhi",) for v in ("u", "v", "wind", "blh_mean", "blh_min", "temp", "rh", "rain")
] + [f"{p}_{v}_prev" for p in ("haryana", "punjab") for v in ("u", "v")]
VARIANTS = {"low": WEATHER_FEATURES + ["day_of_season"], "high": WEATHER_FEATURES}
LGB_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.03,
    "num_leaves": 8,
    "min_data_in_leaf": 15,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 0,
}
ROUNDS, BACKFIT_ROUNDS = 300, 4
MODEL_DIR = config.MODELS_DIR / "smoke"
EVAL = config.EVAL_DIR / "smoke"
DELHI_LAT, DELHI_LON = data.DELHI


# ---------------------------------------------------------------- features


def fire_points(fires: pd.DataFrame, weather: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Each fire with its distance band and how directly that day's wind carries it to Delhi."""
    f = fires[["latitude", "longitude", "acq_date", "cell"]].copy()
    f["date"] = pd.to_datetime(f["acq_date"]).dt.date
    f["state"] = grid.loc[f["cell"], "state"].to_numpy()
    f["district"] = grid.loc[f["cell"], "district"].to_numpy()
    lat, lon = f["latitude"].to_numpy(), f["longitude"].to_numpy()
    dy = (DELHI_LAT - lat) * 111.0
    dx = (DELHI_LON - lon) * 111.0 * np.cos(np.deg2rad((lat + DELHI_LAT) / 2))
    dist = np.hypot(dx, dy)
    f["band"] = pd.cut(dist, [lo for lo, _ in BANDS.values()] + [2000], labels=list(BANDS)).astype(str)
    # wind at the fire's side of the map (Punjab or Haryana point) on the day it burned
    w = weather.reset_index()
    w["date"] = pd.to_datetime(w["date"]).dt.date
    point = np.where(f["state"] == "Punjab", "punjab", "haryana")
    u = np.full(len(f), np.nan)
    v = np.full(len(f), np.nan)
    for p in ("punjab", "haryana"):
        m = point == p
        merged = f.loc[m, ["date"]].merge(w[["date", f"{p}_u", f"{p}_v"]], on="date", how="left")
        u[m], v[m] = merged[f"{p}_u"].to_numpy(), merged[f"{p}_v"].to_numpy()
    speed = np.hypot(u, v) + 1e-6
    # cosine between where the wind goes and the direction from the fire to Delhi, floored at 0
    f["toward_delhi"] = np.nan_to_num(np.clip((u * dx + v * dy) / (speed * dist), 0, None))
    return f


def daily_fire_index(points: pd.DataFrame, days: list[date]) -> pd.DataFrame:
    """Per day t: smoke-weighted fires per band over t-1..t-3 (log scale)."""
    per_day = points.groupby(["date", "band"])["toward_delhi"].sum().unstack("band")
    per_day = per_day.reindex(columns=list(BANDS)).fillna(0)
    rows = []
    for t in days:
        window = [t - timedelta(days=k) for k in (1, 2, 3)]
        total = per_day.reindex(window).fillna(0).sum()
        rows.append({f"fires_{b}": float(np.log1p(total[b])) for b in BANDS})
    return pd.DataFrame(rows, index=pd.Index(days, name="date"))


def weather_features(weather: pd.DataFrame, days: list[date]) -> pd.DataFrame:
    w = weather.copy()
    w.index = pd.to_datetime(w.index).date
    out = w.reindex(days)[[c for c in WEATHER_FEATURES if not c.endswith("_prev")]]
    prev = w.reindex([d - timedelta(days=1) for d in days])
    for p in ("haryana", "punjab"):  # upwind wind the day before: smoke takes about a day
        for v in ("u", "v"):
            out[f"{p}_{v}_prev"] = prev[f"{p}_{v}"].to_numpy()
    out.index.name = "date"
    return out


def season_table(
    year: int, fires: pd.DataFrame, weather: pd.DataFrame, grid: pd.DataFrame, days: list[date] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    start, end = config.season_bounds(year)
    days = days or [start + timedelta(days=i) for i in range((end - start).days + 1)]
    points = fire_points(fires, weather, grid)
    table = weather_features(weather, days).join(daily_fire_index(points, days))
    table["day_of_season"] = [(d - start).days for d in days]
    table["year"] = year
    return table, points


def build_table(years: list[int]) -> pd.DataFrame:
    from parali.pipeline import build

    grid = build.step_grid().set_index("cell")
    parts = []
    for y in years:
        table, _ = season_table(y, build.load_fires([y]), data.season_weather(y), grid)
        parts.append(table.join(data.season_pm25(y)))
    return pd.concat(parts)


# ---------------------------------------------------------------- model


class SmokeModel:
    """One variant (low or high): weather model g plus the non-negative fire term."""

    def __init__(self, features: list[str]):
        self.features = features
        self.booster: lgb.Booster | None = None
        self.beta = np.zeros(len(FIRE_FEATURES))
        self.intercept = 0.0

    def fit(self, table: pd.DataFrame) -> SmokeModel:
        from sklearn.linear_model import LinearRegression

        y = np.log(table["pm25"].to_numpy())
        fire_part = np.zeros(len(table))
        for _ in range(BACKFIT_ROUNDS):
            self.booster = lgb.train(LGB_PARAMS, lgb.Dataset(table[self.features], y - fire_part), ROUNDS)
            rest = y - self.booster.predict(table[self.features])
            lin = LinearRegression(positive=True).fit(table[FIRE_FEATURES], rest)
            self.beta, self.intercept = lin.coef_, float(lin.intercept_)
            fire_part = table[FIRE_FEATURES].to_numpy() @ self.beta
        return self

    def fire_term(self, table: pd.DataFrame) -> np.ndarray:
        return table[FIRE_FEATURES].to_numpy() @ self.beta

    def predict(self, table: pd.DataFrame, fires: bool = True) -> np.ndarray:
        log_pm = self.booster.predict(table[self.features]) + self.intercept
        return np.exp(log_pm + (self.fire_term(table) if fires else 0.0))

    def share(self, table: pd.DataFrame) -> np.ndarray:
        return 1 - np.exp(-self.fire_term(table))

    def save(self, name: str) -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(MODEL_DIR / f"{name}.txt"))
        (MODEL_DIR / f"{name}.json").write_text(
            json.dumps(
                {
                    "features": self.features,
                    "beta": dict(zip(FIRE_FEATURES, self.beta.round(5).tolist(), strict=True)),
                    "intercept": self.intercept,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, name: str) -> SmokeModel:
        meta = json.loads((MODEL_DIR / f"{name}.json").read_text(encoding="utf-8"))
        m = cls(meta["features"])
        m.booster = lgb.Booster(model_file=str(MODEL_DIR / f"{name}.txt"))
        m.beta = np.array([meta["beta"][f] for f in FIRE_FEATURES])
        m.intercept = meta["intercept"]
        return m


def load_models() -> dict[str, SmokeModel]:
    return {v: SmokeModel.load(v) for v in VARIANTS}


# ---------------------------------------------------------------- evaluation


def _scores(pred: np.ndarray, obs: np.ndarray, peak: np.ndarray) -> dict:
    err = np.abs(pred - obs)
    return {
        "mae": round(float(err.mean()), 1),
        "mae_peak": round(float(err[peak].mean()), 1),  # 15 Oct - 20 Nov, the smoky weeks
        "corr": round(float(np.corrcoef(np.log(pred), np.log(obs))[0, 1]), 3),
    }


def evaluate(table: pd.DataFrame, models: dict[str, SmokeModel], weather_only: SmokeModel) -> dict:
    t = table.dropna(subset=["pm25"]).copy()
    t["pm_prev1"] = t.groupby("year")["pm25"].shift(1)
    t["pm_prev4"] = t.groupby("year")["pm25"].shift(4)
    train = t[t["year"].isin(TRAIN_YEARS)]
    week = (train["day_of_season"] // 7).rename("week")
    climatology = np.log(train["pm25"]).groupby(week).mean()
    out = {}
    for year in (VALID_YEAR, TEST_YEAR):
        s = t[t["year"] == year]
        obs, peak = s["pm25"].to_numpy(), s["day_of_season"].between(30, 66).to_numpy()
        clim = np.exp(climatology.reindex(s["day_of_season"] // 7).fillna(climatology.mean()).to_numpy())
        ok = s["pm_prev4"].notna().to_numpy()
        out[str(year)] = {
            "days": int(len(s)),
            "season_average": _scores(clim, obs, peak),
            "weather_only": _scores(weather_only.predict(s), obs, peak),
            "weather_and_fires": _scores(models["low"].predict(s), obs, peak),
            "yesterday_measured": _scores(s["pm_prev1"].to_numpy()[ok], obs[ok], peak[ok]),
            "measured_4_days_before": _scores(s["pm_prev4"].to_numpy()[ok], obs[ok], peak[ok]),
            "fire_share_low": round(float(models["low"].share(s).mean()), 3),
            "fire_share_high": round(float(models["high"].share(s).mean()), 3),
            "fire_share_peak_low": round(float(models["low"].share(s)[peak].mean()), 3),
            "fire_share_peak_high": round(float(models["high"].share(s)[peak].mean()), 3),
        }
    return out


# ---------------------------------------------------------------- outputs


def district_shares(points: pd.DataFrame, d: date, models: dict[str, SmokeModel]) -> list[dict]:
    """Where the day's fire smoke came from: each district's part of the fire term, as a share of
    the fire smoke (not of all PM2.5). A district counts by its fires in the 3-day window, weighted
    by how directly the wind carried them to Delhi and by its band's coefficient; the low and high
    variants are averaged so both distance bands they rely on are represented."""
    window = [d - timedelta(days=k) for k in (1, 2, 3)]
    p = points[points["date"].isin(window)]
    if p.empty:
        return []
    parts = []
    for m in models.values():
        beta = dict(zip(BANDS, m.beta, strict=True))
        w = (p["toward_delhi"] * p["band"].map(beta).fillna(0)).groupby([p["district"], p["state"]]).sum()
        if w.sum() > 0:
            parts.append(w / w.sum())
    if not parts:
        return []
    total = pd.concat(parts).groupby(level=[0, 1]).sum()
    total = (total / total.sum()).sort_values(ascending=False)
    total = total[total >= 0.01]  # below 1% is noise
    return [
        {"district": dist, "state": st, "share": round(float(v), 3)}
        for (dist, st), v in total.head(6).items()
    ]


def season_series(table: pd.DataFrame, points: pd.DataFrame, models: dict[str, SmokeModel]) -> pd.DataFrame:
    low, high = models["low"], models["high"]
    out = pd.DataFrame(
        {
            "date": table.index,
            "pm25": table["pm25"].to_numpy() if "pm25" in table else np.nan,
            "predicted": low.predict(table).round(1),
            "no_fires": low.predict(table, fires=False).round(1),
            "share_low": low.share(table).round(4),
            "share_high": high.share(table).round(4),
        }
    )
    out["districts"] = [json.dumps(district_shares(points, d, models)) for d in out["date"]]
    return out


def run() -> dict:
    """Train both variants on 2019-2023, evaluate on 2024 and 2025, export the replay season."""
    from parali.pipeline import build

    years = TRAIN_YEARS + [VALID_YEAR, TEST_YEAR]
    table = build_table(years)
    train = table[table["year"].isin(TRAIN_YEARS)].dropna(subset=["pm25"])
    models = {v: SmokeModel(cols).fit(train) for v, cols in VARIANTS.items()}
    weather_only = SmokeModel(VARIANTS["low"])
    weather_only.booster = lgb.train(
        LGB_PARAMS, lgb.Dataset(train[VARIANTS["low"]], np.log(train["pm25"])), ROUNDS
    )
    for name, m in models.items():
        m.save(name)
    metrics = {
        "beta": {
            v: dict(zip(FIRE_FEATURES, m.beta.round(4).tolist(), strict=True)) for v, m in models.items()
        },
        "seasons": evaluate(table, models, weather_only),
    }
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    grid = build.step_grid().set_index("cell")
    test = table[table["year"] == TEST_YEAR]
    _, points = season_table(TEST_YEAR, build.load_fires([TEST_YEAR]), data.season_weather(TEST_YEAR), grid)
    season_series(test, points, models).to_parquet(
        config.DEMO_DIR / f"smoke_{TEST_YEAR}.parquet", index=False
    )
    log.info("Smoke model: %s", json.dumps(metrics["seasons"], indent=1))
    return metrics


def live(fires_now: pd.DataFrame, last_data: date, grid: pd.DataFrame, year: int) -> pd.DataFrame:
    """The live season so far plus the next 3 days. Fires after the last satellite day are
    assumed to continue at the last 3 days' average (the window for day t uses t-1..t-3)."""
    start, _ = config.season_bounds(year)
    end = last_data + timedelta(days=config.HORIZON_DAYS)
    weather = data.fetch_weather(start - timedelta(days=5), end, forecast=True)
    fires = fires_now.copy()
    fires["acq_date"] = pd.to_datetime(fires["acq_date"]).dt.date
    recent = fires[fires["acq_date"] > last_data - timedelta(days=3)]
    filled = [
        recent.assign(acq_date=last_data + timedelta(days=k)).iloc[::3] for k in (1, 2)
    ]  # every third point of the last 3 days ~= one average day
    fires = pd.concat([fires, *filled], ignore_index=True)
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    table, points = season_table(year, fires, weather, grid, days)
    pm = data.fetch_pm25(start, min(end, date.today()))
    table = table.join(pm)
    series = season_series(table, points, load_models())
    series["forecast"] = series["date"] > last_data
    return series
