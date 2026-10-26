"""Delhi smoke model: wind alignment, attribution and the API."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from parali.app.main import app
from parali.smoke import model

DAY = date(2025, 11, 1)


def _weather(u: float, v: float) -> pd.DataFrame:
    w = pd.DataFrame(
        {f"{p}_{c}": [val] for p in ("punjab", "haryana") for c, val in (("u", u), ("v", v))},
        index=pd.Index([DAY], name="date"),
    )
    return w


def _fire(lat: float, lon: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    fires = pd.DataFrame({"latitude": [lat], "longitude": [lon], "acq_date": [DAY], "cell": ["c1"]})
    grid = pd.DataFrame({"state": ["Punjab"], "district": ["Patiala"]}, index=pd.Index(["c1"], name="cell"))
    return fires, grid


def test_wind_blowing_from_the_fire_to_delhi_counts_fully_and_the_reverse_not_at_all():
    fires, grid = _fire(30.3, 76.4)  # Patiala, north-west of Delhi
    lat0, lon0 = model.DELHI_LAT, model.DELHI_LON
    to_delhi = np.array([(lon0 - 76.4) * np.cos(np.deg2rad(29.5)), lat0 - 30.3])
    u, v = 5 * to_delhi / np.linalg.norm(to_delhi)
    toward = model.fire_points(fires, _weather(u, v), grid)
    away = model.fire_points(fires, _weather(-u, -v), grid)
    assert toward["toward_delhi"].iloc[0] == pytest.approx(1.0, abs=0.01)
    assert away["toward_delhi"].iloc[0] == 0.0
    assert toward["band"].iloc[0] == "mid"  # ~210 km from Delhi


def test_fire_window_uses_only_the_three_previous_days():
    pts = pd.DataFrame({"date": [DAY], "band": ["near"], "toward_delhi": [np.e - 1]})
    idx = model.daily_fire_index(pts, [DAY, date(2025, 11, 2), date(2025, 11, 5)])
    assert idx["fires_near"].tolist() == pytest.approx([0.0, 1.0, 0.0])  # same day and 4 days later: no


def test_fire_share_is_zero_without_fires_and_grows_with_them():
    m = model.SmokeModel(["x"])
    m.beta = np.array([0.03, 0.0, 0.0])
    t = pd.DataFrame({"fires_near": [0.0, 3.0, 6.0], "fires_mid": 0.0, "fires_far": 0.0})
    share = m.share(t)
    assert share[0] == 0 and 0 < share[1] < share[2] < 1


def test_smoke_api_returns_a_day_a_range_and_districts():
    client = TestClient(app)
    r = client.get("/api/smoke?season=2025&date=2025-11-02")
    assert r.status_code == 200
    a = r.json()
    day = a["day"]
    assert 0 <= day["share_low"] <= day["share_high"] < 1
    assert day["without_fires"] <= day["predicted"]
    assert 0.5 < sum(x["share"] for x in day["districts"]) <= 1.0001  # the top 6 districts carry most of it
    assert len(a["next"]) == 3 and len(a["series"]) > 80
