import h3
import numpy as np
import pandas as pd

from parali.forecast.evening import EVENING, evening_table

CENTER = h3.latlng_to_cell(30.5, 75.5, 6)
GRID = pd.DataFrame({"cell": [CENTER, *h3.grid_ring(CENTER, 1)]}).assign(district="A")


def _table(day):
    fires = pd.DataFrame({"cell": [CENTER], "date": [pd.Timestamp(day)], "pixels": [2]})
    return evening_table(fires, GRID, 2024).set_index(["cell", "date"])


def test_features_never_see_the_future():
    t = _table("2024-10-20").loc[CENTER]
    before = t[t.index < "2024-10-20"]
    assert (before[EVENING] == 0).all().all()
    assert t.loc["2024-10-20", "eve_1d"] == 2 and t.loc["2024-10-22", "eve_3d"] == 2
    assert t.loc["2024-10-23", "eve_3d"] == 0


def test_target_is_the_next_three_days_only():
    t = _table("2024-10-20").loc[CENTER, "eve_next3_count"]
    assert list(t[t > 0].index.strftime("%d")) == ["17", "18", "19"]


def test_neighbours_and_window():
    t = _table("2024-10-20")
    assert t.loc[(GRID["cell"][1], pd.Timestamp("2024-10-20")), "eve_ring1_3d"] == 2
    dates = t.index.get_level_values("date")
    assert dates.min() == pd.Timestamp("2024-10-03") and dates.max() == pd.Timestamp("2024-11-27")
    assert np.isfinite(t.to_numpy()).all()
