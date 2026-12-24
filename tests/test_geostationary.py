import struct
import zlib

import numpy as np
import pandas as pd
import pytest

from parali.detect import geostationary as g
from parali.detect import geostationary_check as check
from parali.detect import geostationary_season as gs


def test_projection_round_trip():
    lat, lon = np.array([28.6, 31.0, 32.4]), np.array([77.2, 75.5, 74.0])
    back = g.to_latlon(*g.to_pixel(lat, lon))
    assert np.allclose(back[0], lat, atol=1e-6) and np.allclose(back[1], lon, atol=1e-6)


def test_punjab_is_inside_the_crop():
    row, col = g.to_pixel(np.array([28.5, 32.5]), np.array([74.0, 77.5]))
    assert (row > 0).all() and (row < g.CHUNK - g.ROW0).all()
    assert (col > 0).all() and (col < g.COL1 - g.COL0).all()


def test_flagged_pixels_become_nan():
    counts = np.array([16000, 16000 | 0x8000], dtype="<u2")
    t = g.brightness_temperature(counts, "sw038")
    assert 270 < t[0] < 300
    assert np.isnan(t[1])


def test_same_fire_gives_same_power_over_hot_and_cool_ground():
    # The reason for judging fires in MW: equal added radiance is fewer kelvin at midday.
    added = 0.05
    grid = np.linspace(280, 340, 60001)
    rise = [np.interp(g._radiance(b) + added, g._radiance(grid), grid) - b for b in (290.0, 310.0)]
    assert rise[1] < 0.75 * rise[0]


def test_threshold_comes_from_the_noisiest_control_hour():
    control = np.zeros((2, len(g.SLOTS), 100))
    control[:, g.HOURS == 13, 0] = 42
    assert g.pick_threshold(control) == 45


def _image():
    full = np.arange((4 * g.CHUNK) ** 2, dtype="<u4").astype("<u2").reshape(4 * g.CHUNK, 4 * g.CHUNK)
    return full, full[g.ROW0 : g.CHUNK, g.COL0 : g.COL1]


def test_reads_a_compressed_file():
    full, crop = _image()
    head = bytes(51_637) + zlib.compress(full[: g.CHUNK, : g.CHUNK].tobytes())
    assert np.array_equal(g._crop_from_file_start(head, None), crop)


def test_reads_an_uncompressed_file():
    full, crop = _image()
    header = b"\x03\x01" + struct.pack("<QQ", 44_003, full.nbytes)
    head = bytes(500) + header + bytes(44_003 - 500 - len(header))
    data = head + full.tobytes()
    assert np.array_equal(g._crop_from_file_start(data[:1_100_000], lambda a, b: data[a:b]), crop)


def test_background_ignores_the_fire_itself():
    a = np.full((30, 30), 290.0)
    a[15, 15] = 330
    assert g._background(a)[15, 15] == pytest.approx(290)


def test_season_baseline_ignores_the_day_itself_and_far_days():
    dates = pd.date_range("2025-10-01", periods=20)
    contrast = np.zeros((20, 1, 2), "float32")
    contrast[10, 0, 0] = 30  # one fire
    contrast[15:, 0, 1] = 99  # a change more than a week after day 5
    base = gs.baseline(contrast, dates)
    assert base[10, 0, 0] == 0 and base[9, 0, 0] == 0
    assert base[5, 0, 1] == 0


def test_evening_share_corrects_for_cloud():
    # Same burning at midday and in the evening, but half the evening is cloudy.
    hot = np.zeros((4, len(gs.SLOTS), 10), bool)
    clear = np.ones_like(hot)
    hot[:, gs.MIDDAY, :2] = True
    clear[:, gs.EVENING, 5:] = False
    hot[:, gs.EVENING, :1] = True
    assert gs.evening_share(hot, clear)[0] == pytest.approx(0.5)


def test_midday_and_evening_have_the_same_number_of_images():
    assert gs.MIDDAY.sum() == gs.EVENING.sum() == 9


def test_cloud_edge_is_not_a_fire(tmp_path, monkeypatch):
    # Both pixels stand out at 3.8 um minus 11.2 um; only the first is warm at 11.2 um.
    kelvin = {"sw038": np.full((40, 40), 295.0), "ir112": np.full((40, 40), 292.0)}
    kelvin["sw038"][10, 10], kelvin["ir112"][10, 10] = 320, 293  # fire
    kelvin["sw038"][30, 30], kelvin["ir112"][30, 30] = 305, 285  # edge of a cloud
    monkeypatch.setattr(g, "CROPS", tmp_path)
    monkeypatch.setattr(g, "brightness_temperature", lambda a, ch: a)
    for ch, t in kelvin.items():
        np.save(tmp_path / f"d_0900_{ch}.npy", t)
    assert g.contrast("d", "0900")[30, 30] > 10
    strict = g.contrast("d", "0900", gs.COLDEST)
    assert strict[10, 10] > 10 and np.isnan(strict[30, 30])


def test_year_change_counts_clear_sky_not_images():
    clear = np.full((40, 2), 100)
    even = (np.tile([2, 2], (40, 1)), clear)
    late = (np.tile([1, 9], (40, 1)), clear)
    assert check.year_change(even, late) == [0.4, 0.4, 0.4]
    # Half the midday sky was cloudy: the same fires per clear pixel, so no change.
    assert check.share(np.tile([1, 2], (40, 1)), np.tile([50, 100], (40, 1))) == 0.5
