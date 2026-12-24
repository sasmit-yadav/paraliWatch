"""Live mode after S-NPP was switched off (2 Nov 2026): NOAA-20 takes over, finished seasons are
kept, nothing is rebuilt between seasons, and the FIRMS key never reaches an error message."""

import json
import subprocess
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
import requests

from parali import config, live
from parali.forecast import export
from parali.pipeline import build, download


def _days(first, last):
    n = (last - first).days + 1
    return pd.DataFrame({"acq_date": [first + timedelta(days=i) for i in range(n)]})


@pytest.fixture
def feeds(monkeypatch):
    """Both satellites answer for every day asked, tagged with their name."""

    def fetch(year, cells, today, satellite="snpp"):
        start, end = config.season_bounds(year)
        return _days(start, min(end, today)).assign(satellite=satellite)

    monkeypatch.setattr(live, "fetch_fires", fetch)


def test_noaa20_takes_over_the_day_after_snpp_stopped(feeds):
    fires, used = live.season_fires(2026, set(), date(2026, 11, 10))
    assert used == ["snpp", "noaa20"]
    by_day = fires.set_index("acq_date")["satellite"]
    assert by_day.index.is_unique  # one satellite per day: counts stay comparable with training
    assert by_day[date(2026, 11, 2)] == "snpp" and by_day[date(2026, 11, 3)] == "noaa20"
    assert max(by_day.index) == date(2026, 11, 10)


def test_other_seasons_use_one_satellite(feeds):
    assert live.season_fires(2025, set(), date(2025, 12, 1))[1] == ["snpp"]
    assert live.season_fires(2027, set(), date(2027, 10, 1))[1] == ["noaa20"]


def test_old_days_come_from_the_standard_feed_when_the_live_feed_dropped_them(monkeypatch, tmp_path):
    header = "latitude,longitude,acq_date,acq_time,confidence,frp,daynight"
    urls = []

    class Answer:
        def __init__(self, url):
            self.text = header + ("\n" if "_NRT/" in url else "\n30,75,2025-09-16,800,n,2,D\n")

    monkeypatch.setenv("FIRMS_MAP_KEY", "k")
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    monkeypatch.setattr(live, "get", lambda url: urls.append(url) or Answer(url))
    live.fetch_fires(2025, set(), date(2025, 10, 5))
    assert any("/VIIRS_SNPP_SP/" in u for u in urls)
    assert "2025-09-16" in (tmp_path / "firms_live" / "2025-09-15_5.csv").read_text()


def test_weather_requests_split_where_the_forecast_api_ends():
    today = date(2026, 12, 24)
    parts = download.split_for_forecast_api(date(2026, 9, 10), date(2026, 12, 18), today)
    assert [p[0] for p in parts] == [config.OPEN_METEO_ARCHIVE_URL, config.OPEN_METEO_FORECAST_URL]
    assert parts[0][2] + timedelta(days=1) == parts[1][1]  # no gap, no repeat
    recent = download.split_for_forecast_api(date(2026, 12, 1), date(2026, 12, 26), today)
    assert recent == [(config.OPEN_METEO_FORECAST_URL, date(2026, 12, 1), date(2026, 12, 26))]


def test_key_is_not_in_errors(monkeypatch):
    monkeypatch.setenv("FIRMS_MAP_KEY", "secret-key")
    url = "https://firms.example/api/area/csv/secret-key/VIIRS"

    def refuse(*a, **k):
        r = requests.Response()
        r.status_code, r.url = 403, url
        return r

    monkeypatch.setattr(download.requests, "get", refuse)
    with pytest.raises(requests.HTTPError) as err:
        download.get(url)
    assert "secret-key" not in str(err.value) and "403" in str(err.value)

    failed = subprocess.CompletedProcess(
        [], 1, stdout="", stderr=f"Traceback\nRuntimeError: Giving up on {url}"
    )
    monkeypatch.setattr(live.subprocess, "run", lambda *a, **k: failed)
    with pytest.raises(RuntimeError) as err:
        live.refresh_in_child()
    assert "Giving up" in str(err.value) and "secret-key" not in str(err.value)


def test_no_rebuild_between_seasons(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LIVE_DIR", tmp_path)

    def built(on):
        (tmp_path / "meta.json").write_text(json.dumps({"season": 2026, "built_at": f"{on}T00:00:00+00:00"}))

    monkeypatch.setattr(live, "current_season", lambda: 2026)
    built("2026-12-24")
    assert not live.stale()  # finished and settled
    built("2026-12-16")
    assert live.stale() or date.today() < date(2026, 12, 17)  # the last days may still change
    monkeypatch.setattr(live, "current_season", lambda: 2027)
    built("2026-12-24")
    monkeypatch.setattr(config, "LIVE_REFRESH_HOURS", -1e6)
    assert live.stale()  # a new season starts by itself


def test_finished_season_becomes_history(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    fires, weather = _days(date(2026, 11, 1), date(2026, 11, 3)), pd.DataFrame({"date": [date(2026, 11, 1)]})
    live.keep_season(2026, fires, weather, date(2026, 12, 20))
    assert live.past_seasons(2027) == config.YEARS  # not settled yet
    live.keep_season(2026, fires, weather, date(2026, 12, 24))
    assert live.past_seasons(2027) == [*config.YEARS, 2026]
    assert len(pd.read_parquet(build.fires_path(2026))) == 3


def test_rebuild_keeps_reasons_of_unchanged_rows(monkeypatch, tmp_path):
    n = 6
    test = pd.DataFrame({"date": [date(2026, 11, d) for d in (1, 1, 1, 2, 2, 2)], "cell": list("abcabc")})
    for i, name in enumerate(export.CONTEXT):
        test[name] = np.arange(n, dtype=float) + i
    test = test.assign(raw=np.linspace(0.1, 0.6, n), prob=0.1, fires_next3_count=0.0)
    explained = []

    def explain(_, frame):
        explained.append(len(frame))
        out = {}
        for k in (1, 2, 3):
            out[f"reason{k}"] = np.array([export.CONTEXT[k]] * len(frame))
            out[f"reason{k}_shap"] = frame["raw"].to_numpy(dtype=np.float32) / k
        return pd.DataFrame(out, index=frame.index)

    monkeypatch.setattr(export, "explain", explain)
    fires = pd.DataFrame(
        columns=["latitude", "longitude", "acq_date", "acq_time", "frp", "daynight", "cell"], dtype=object
    )
    export.write_season(None, test, tmp_path, 2026, fires)
    first = pd.read_parquet(tmp_path / "forecast_2026.parquet")
    changed = test.copy()
    changed.loc[5, "raw"] = 0.9
    export.write_season(None, changed, tmp_path, 2026, fires, previous=first)
    again = pd.read_parquet(tmp_path / "forecast_2026.parquet")
    assert explained == [6, 1]  # only the changed row
    pd.testing.assert_frame_equal(again.iloc[:5], first.iloc[:5], check_categorical=False)
    assert again["reason1_shap"].iloc[5] == pytest.approx(0.9)


def test_model_files_keep_their_line_ends():
    """git archive on Windows (how the server gets the code) must not rewrite the models."""
    if not (config.ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    names = [p.relative_to(config.ROOT).as_posix() for p in config.MODELS_DIR.rglob("*.txt")]
    out = subprocess.run(
        ["git", "check-attr", "text", "--", *names], cwd=config.ROOT, capture_output=True, text=True
    ).stdout.splitlines()
    assert len(out) == len(names) > 0 and all(line.endswith("text: unset") for line in out)
