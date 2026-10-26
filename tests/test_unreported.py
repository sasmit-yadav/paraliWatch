"""Possible unreported burns: the burn signal, blocks, distance to detections, and the API."""

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from parali.app.main import app
from parali.detect import hidden


def _img(vis: float, nir: float, swir1: float = 0.25, swir2: float = 0.2, size: int = 20) -> np.ndarray:
    bands = [vis, vis, vis, nir, swir1, swir2]
    return np.stack([np.full((size, size), b, np.float32) for b in bands])


def test_burned_field_goes_dark_but_harvested_field_does_not_count():
    standing = hidden.indices(_img(vis=0.05, nir=0.35))
    burned = hidden.indices(_img(vis=0.04, nir=0.10))  # char: dark in NIR and visible
    harvested = hidden.indices(_img(vis=0.12, nir=0.22))  # pale straw: NIR falls, visible rises
    assert hidden.new_dark(standing, burned).all()
    assert not hidden.new_dark(standing, harvested).any()


def test_blocks_are_400_m_squares():
    a = np.arange(40 * 30, dtype=np.float32).reshape(40, 30)
    b = hidden._blocks(a)
    assert b.shape == (4, 3, 100)
    assert b[1, 2].mean() == a[10:20, 20:30].mean()


def test_pair_features_flag_the_block_that_burned():
    pre = _img(vis=0.05, nir=0.35)
    post = pre.copy()
    post[:, :10, :10] = _img(vis=0.04, nir=0.10, size=10)  # top-left block burns
    feats, usable = hidden.pair_features(pre, post, np.ones((20, 20), bool))
    assert usable.all()
    assert feats["dark_share"][0, 0] == 1 and feats["dark_share"][1, 1] == 0
    assert feats["nb_dark_share_max"][1, 1] == 1  # its neighbours see it (VIIRS location error)


def test_candidates_must_be_far_from_any_viirs_detection():
    t = pd.DataFrame(
        {"pre": ["2025-11-02"] * 2, "post": ["2025-11-07"] * 2, "lat": [30.0, 30.2], "lon": [75.0, 75.0]}
    )
    fires = pd.DataFrame(
        {"latitude": [30.001], "longitude": [75.001], "acq_date": ["2025-11-03"], "acq_time": [800]}
    )
    assert hidden._far_from_detections(t, fires).tolist() == [False, True]


def test_unreported_api_shows_top_candidates_and_study_areas():
    client = TestClient(app)
    d = client.get("/api/unreported?season=2025&date=2025-11-07").json()
    assert len(d["areas"]) == 3
    w = d["window"]
    assert w["count"] == sum(w["by_area"].values()) >= len(d["features"])
    assert len(d["features"]) <= w["shown_per_area"] * len(w["by_area"])
