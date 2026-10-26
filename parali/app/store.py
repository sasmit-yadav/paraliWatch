"""Loads the demo files once and answers the API's questions from memory."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cached_property
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from parali import config
from parali.app.explain import describe


@dataclass
class Store:
    demo_dir: Path = config.DEMO_DIR
    year: int = config.TEST_YEARS[0]
    live: bool = False  # live season: open on the latest day; recent outcomes are not known yet
    UNREPORTED_SHOWN = 40  # possible unreported burns drawn per study area (highest scores)

    @cached_property
    def grid(self) -> pd.DataFrame:
        return pd.read_parquet(self.demo_dir / "grid.parquet").set_index("cell")

    @cached_property
    def forecast(self) -> pd.DataFrame:
        df = pd.read_parquet(self.demo_dir / f"forecast_{self.year}.parquet")
        df["cell"] = df["cell"].astype(str)
        df["date"] = pd.to_datetime(df["date"]).dt.date
        # percentile rank within each day: "top 5% of cells today"
        df["pct_rank"] = df.groupby("date")["raw"].rank(pct=True, method="max").astype(np.float32)
        return df

    @cached_property
    def fires(self) -> pd.DataFrame:
        df = pd.read_parquet(self.demo_dir / f"fires_{self.year}.parquet")
        df["acq_date"] = pd.to_datetime(df["acq_date"]).dt.date
        return df

    @cached_property
    def smoke(self) -> pd.DataFrame | None:
        """Delhi PM2.5, the smoke model's estimate and the fires' share per day (parali.smoke)."""
        path = self.demo_dir / f"smoke_{self.year}.parquet"
        if not path.exists():
            return None
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"]).dt.date
        if "forecast" not in df:
            df["forecast"] = False
        return df.set_index("date")

    def smoke_day(self, d: date) -> dict | None:
        s = self.smoke
        if s is None or d not in s.index:
            return None

        def row(day: date) -> dict:
            r = s.loc[day]
            pm = None if pd.isna(r["pm25"]) else round(float(r["pm25"]), 1)
            return {
                "date": day.isoformat(),
                "measured": pm,
                "predicted": float(r["predicted"]),
                "without_fires": float(r["no_fires"]),
                "share_low": float(r["share_low"]),
                "share_high": float(r["share_high"]),
                "forecast": bool(r["forecast"]),
            }

        measured = s.dropna(subset=["pm25"])
        measured = measured[~measured["forecast"]]
        err = (measured["predicted"] - measured["pm25"]).abs()
        return {
            "day": {**row(d), "districts": json.loads(s.loc[d, "districts"])},
            "next": [row(d + timedelta(days=k)) for k in (1, 2, 3) if d + timedelta(days=k) in s.index],
            "series": [row(day) for day in s.index],
            "score": {"days": int(len(err)), "mae": round(float(err.mean()), 1) if len(err) else None},
        }

    @cached_property
    def unreported(self) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        """Possible unreported burns (parali.detect.hidden): candidate blocks, and every Sentinel-2
        window per study area with its counts."""
        cand_path = self.demo_dir / f"unreported_{self.year}.parquet"
        win_path = self.demo_dir / f"unreported_windows_{self.year}.parquet"
        if not (cand_path.exists() and win_path.exists()):
            return None
        cand, windows = pd.read_parquet(cand_path), pd.read_parquet(win_path)
        for df in (cand, windows):
            df["pre"] = pd.to_datetime(df["pre"]).dt.date
            df["post"] = pd.to_datetime(df["post"]).dt.date
        return cand, windows

    def unreported_geojson(self, d: date) -> dict:
        """Each study area's latest window that ended on or before the date (the images an officer
        would have had that morning), within the last 10 days; the top candidates of those windows."""
        empty = {"type": "FeatureCollection", "features": [], "window": None}
        if self.unreported is None:
            return empty
        cand, windows = self.unreported
        recent = windows[(windows["post"] <= d) & (windows["post"] >= d - timedelta(days=10))]
        if recent.empty:
            return empty
        latest = recent.loc[recent.groupby("area")["post"].idxmax()]
        w = cand.merge(latest[["area", "pre", "post"]], on=["area", "pre", "post"])
        top = w.sort_values("score", ascending=False).groupby("area").head(self.UNREPORTED_SHOWN)
        return {
            "type": "FeatureCollection",
            "window": {
                "from": latest["pre"].min().isoformat(),
                "to": latest["post"].max().isoformat(),
                "count": int(latest["candidates"].sum()),
                "detected": int(latest["detected"].sum()),
                "by_area": {r.area: int(r.candidates) for r in latest.itertuples(index=False)},
                "shown_per_area": self.UNREPORTED_SHOWN,
            },
            "features": [
                {
                    "type": "Feature",
                    "properties": {"area": r.area, "score": round(float(r.score), 4)},
                    "geometry": {"type": "Point", "coordinates": [float(r.lon), float(r.lat)]},
                }
                for r in top.itertuples(index=False)
            ],
        }

    @cached_property
    def districts(self) -> dict:
        return json.loads((self.demo_dir / "districts.geojson").read_text(encoding="utf-8"))

    @cached_property
    def boundaries(self) -> dict[str, list[list[float]]]:
        out = {}
        for cell in self.grid.index:
            ring = [[round(lon, 5), round(lat, 5)] for lat, lon in h3.cell_to_boundary(cell)]
            out[cell] = ring + [ring[0]]
        return out

    @cached_property
    def dates(self) -> list[date]:
        return sorted(self.forecast["date"].unique())

    def default_date(self) -> date:
        """Live: the latest day. Replay: the day with the most fires in the following 3 days."""
        if self.live:
            return self.dates[-1]
        totals = self.forecast.groupby("date")["fires_next3_count"].sum()
        return totals.idxmax()

    @cached_property
    def season(self) -> list[dict]:
        """One row per day: fires detected that day, expected fire cells (sum of probabilities)
        and cells at high risk (>= 20%). Feeds the season timeline above the map."""
        per_day = self.forecast.groupby("date").agg(
            expected=("prob", "sum"), high=("prob", lambda p: int((p >= 0.2).sum()))
        )
        fires = self.fires.groupby("acq_date").size()
        return [
            {
                "date": d.isoformat(),
                "fires": int(fires.get(d, 0)),
                "expected_cells": round(float(row.expected), 1),
                "high_risk_cells": int(row.high),
            }
            for d, row in per_day.iterrows()
        ]

    def day(self, d: date) -> pd.DataFrame:
        return self.forecast[self.forecast["date"] == d]

    def risk_geojson(self, d: date, min_prob: float = 0.0) -> dict:
        key = (d, min_prob)
        if key not in self._risk_cache:  # built once per day: 2,455 hexagons
            self._risk_cache[key] = self._risk_geojson(d, min_prob)
        return self._risk_cache[key]

    @cached_property
    def _risk_cache(self) -> dict:
        return {}

    def _risk_geojson(self, d: date, min_prob: float = 0.0) -> dict:
        day = self.day(d)
        day = day[day["prob"] >= min_prob]
        features = []
        for row in day.itertuples(index=False):
            g = self.grid.loc[row.cell]
            features.append(
                {
                    "type": "Feature",
                    "id": row.cell,
                    "properties": {
                        "cell": row.cell,
                        "prob": float(row.prob),
                        "pct_rank": float(row.pct_rank),
                        "district": g["district"],
                        "state": g["state"],
                    },
                    "geometry": {"type": "Polygon", "coordinates": [self.boundaries[row.cell]]},
                }
            )
        return {"type": "FeatureCollection", "features": features}

    def fires_geojson(self, d: date, days: int = 1) -> dict:
        start = d - timedelta(days=days - 1)
        f = self.fires[(self.fires["acq_date"] >= start) & (self.fires["acq_date"] <= d)]
        return {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {
                        "date": r.acq_date.isoformat(),
                        "time": str(r.acq_time).zfill(4),
                        "frp": float(r.frp),
                        "daynight": r.daynight,
                    },
                    "geometry": {"type": "Point", "coordinates": [float(r.longitude), float(r.latitude)]},
                }
                for r in f.itertuples(index=False)
            ],
        }

    def top(self, d: date, n: int = 10) -> list[dict]:
        day = self.day(d).nlargest(n, "raw")
        return [self._summary(r) for r in day.itertuples(index=False)]

    def _summary(self, r) -> dict:
        g = self.grid.loc[r.cell]
        return {
            "cell": r.cell,
            "district": g["district"],
            "state": g["state"],
            "lat": round(float(g["lat"]), 4),
            "lon": round(float(g["lon"]), 4),
            "prob": float(r.prob),
            "pct_rank": float(r.pct_rank),
        }

    def cell(self, cell: str, d: date) -> dict | None:
        day = self.day(d)
        rows = day[day["cell"] == cell]
        if rows.empty:
            return None
        r = rows.iloc[0]
        out = self._summary(next(rows.itertuples(index=False)))
        reasons = []
        for k in (1, 2, 3):
            feat = str(r[f"reason{k}"])
            value = r.get(f"reason{k}_value")
            value = None if value is None or pd.isna(value) else float(value)
            reasons.append(
                {
                    "feature": feat,
                    "value": value,
                    "shap": float(r[f"reason{k}_shap"]),
                    "text": describe(feat, value),
                }
            )
        history_start = d - timedelta(days=13)
        hist = self.fires[
            (self.fires["cell"] == cell)
            & (self.fires["acq_date"] >= history_start)
            & (self.fires["acq_date"] <= d)
        ]
        counts = hist.groupby("acq_date").size()
        out.update(
            date=d.isoformat(),
            reasons=reasons,
            fires_next3_actual=None if pd.isna(r["fires_next3_count"]) else int(r["fires_next3_count"]),
            history=[
                {
                    "date": (history_start + timedelta(days=i)).isoformat(),
                    "fires": int(counts.get(history_start + timedelta(days=i), 0)),
                }
                for i in range(14)
            ],
        )
        return out

    def district_summary(self, d: date) -> list[dict]:
        day = self.day(d).merge(self.grid[["district", "state"]], left_on="cell", right_index=True)
        g = (
            day.groupby(["district", "state"])
            .agg(
                expected_fire_cells=("prob", "sum"),
                high_risk_cells=("pct_rank", lambda s: int((s >= 0.9).sum())),
                cells=("cell", "size"),
            )
            .reset_index()
            .sort_values("expected_fire_cells", ascending=False)
        )
        g["expected_fire_cells"] = g["expected_fire_cells"].round(1)
        return g.to_dict(orient="records")
