"""Live mode with one or two satellites, run end to end without the network: the 2025 season
stands in for "today's" feed, so the rebuild, the model choice and the scoring are all exercised."""

from datetime import date

import pandas as pd
import pytest

from parali import config, live
from parali.pipeline import build

pytestmark = pytest.mark.skipif(
    not (
        build.fires_path(2025).exists() and (config.PROCESSED_DIR / "fires_noaa20" / "2025.parquet").exists()
    ),
    reason="needs data/processed fires for both satellites",
)
TODAY = date(2025, 11, 10)


def _fake_feeds(monkeypatch, tmp_path, satellites):
    noaa = pd.read_parquet(config.PROCESSED_DIR / "fires_noaa20" / "2025.parquet")
    snpp = build.load_fires([2025])
    calls = []

    def fetch_fires(year, cells, today, satellite="snpp"):
        calls.append(satellite)
        f = noaa if satellite == "noaa20" else snpp
        return f[pd.to_datetime(f["acq_date"]).dt.date <= today].assign(
            acq_date=lambda x: pd.to_datetime(x["acq_date"]).dt.date
        )

    def fetch_weather(year, points, today):
        w = build.load_weather([2025])
        return w[pd.to_datetime(w["date"]).dt.date <= today]

    monkeypatch.setattr(live, "fetch_fires", fetch_fires)
    monkeypatch.setattr(live, "fetch_weather", fetch_weather)
    monkeypatch.setattr(live, "_smoke", lambda *a, **k: False)
    monkeypatch.setattr(live, "_unreported", lambda *a, **k: False)
    monkeypatch.setattr(config, "LIVE_DIR", tmp_path)
    monkeypatch.setattr(config, "LIVE_SATELLITES", satellites)
    return calls


def test_live_one_satellite(monkeypatch, tmp_path):
    calls = _fake_feeds(monkeypatch, tmp_path, ["snpp"])
    meta = live.refresh(TODAY)
    assert calls == ["snpp"] and meta["satellites"] == ["snpp"] and "NOAA-20" not in meta["source"]
    assert meta["metrics"]["days_scored"] > 0


def test_live_two_satellites_uses_the_two_satellite_model(monkeypatch, tmp_path):
    if not (config.NOAA20_MODEL_DIR / "forecast.txt").exists():
        pytest.skip("models/noaa20 not trained")
    calls = _fake_feeds(monkeypatch, tmp_path, ["snpp", "noaa20"])
    meta = live.refresh(TODAY)
    assert calls == ["snpp", "noaa20"] and meta["satellites"] == ["snpp", "noaa20"]
    assert "NOAA-20" in meta["source"]
    one = len(build.load_fires([2025]).pipe(lambda f: f[pd.to_datetime(f["acq_date"]).dt.date <= TODAY]))
    assert meta["fire_points"] > one  # the map and outcomes count both satellites
    assert meta["metrics"]["model"]["pr_auc"] > meta["metrics"]["best_rule"]["pr_auc"]


def test_nrt_url_names_the_satellite(monkeypatch, tmp_path):
    urls = []

    class R:
        text = "latitude,longitude,acq_date,acq_time,confidence,frp,daynight\n"

    monkeypatch.setenv("FIRMS_MAP_KEY", "k")
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    monkeypatch.setattr(live, "get", lambda url: urls.append(url) or R())
    live.fetch_fires(2025, set(), date(2025, 9, 20), satellite="noaa20")
    assert urls and all("/VIIRS_NOAA20_NRT/" in u for u in urls)
