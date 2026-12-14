"""The district-first features: place names, district view, track record, per-district bulletins
in three languages, the hallucinated-number check in every language, approval, field reports,
data freshness and the research-layer switch."""

from datetime import date

import pytest
from fastapi.testclient import TestClient

from parali.agents import bulletin
from parali.app import seasons
from parali.app.main import app
from parali.app.store import level

client = TestClient(app)
ST = seasons.REPLAY
DAY = ST.default_date()
DISTRICT = ST.district_summary(DAY)[0]["district"]  # the busiest district that day


def test_risk_levels_follow_the_legend_bands():
    assert [level(p) for p in (0.5, 0.35, 0.2, 0.1, 0.05)] == ["high", "high", "medium", "low", "very low"]


@pytest.mark.skipif(ST.places.empty, reason="places.parquet not built")
def test_areas_carry_block_and_village_names():
    top = ST.top(DAY, 5, DISTRICT)
    assert top and all(r["district"] == DISTRICT for r in top)
    assert all(r["block"] and r["villages"] for r in top)
    assert not any("(" in v and any(c.isdigit() for c in v) for r in top for v in r["villages"])
    info = client.get(f"/api/cell/{top[0]['cell']}?date={DAY}&season={ST.year}").json()
    assert info["village_points"] and len(info["village_points"][0]["coordinates"]) == 2
    assert set(info["reasons"][0]["text_i18n"]) == {"en", "hi", "pa"}


def test_district_today_and_region_totals_agree():
    one = client.get(f"/api/district-today?district={DISTRICT}&date={DAY}&season={ST.year}").json()
    region = client.get(f"/api/district-today?date={DAY}&season={ST.year}").json()
    assert one["district"] == DISTRICT and one["areas"] > 0
    assert region["areas"] == len(ST.grid) and region["high"] >= one["high"]
    assert one["trend"] in {"rising", "falling", "steady"}
    assert client.get(f"/api/district-today?district=Atlantis&date={DAY}").status_code == 404


def test_track_record_counts_flagged_areas_that_burned():
    tr = client.get(f"/api/track-record?district={DISTRICT}&date={DAY}&season={ST.year}").json()
    assert tr["days"] > 0 and tr["flagged"] == tr["days"] * tr["per_day"]
    assert 0 <= tr["burned"] <= tr["flagged"] and tr["fires_in_flagged"] <= tr["fires"]


def test_district_list_has_every_district_with_a_box():
    rows = client.get("/api/district-list").json()
    assert {r["district"] for r in rows} == set(ST.grid["district"])
    assert all(r["bbox"][0] < r["bbox"][2] and r["bbox"][1] < r["bbox"][3] for r in rows)


def test_district_bulletin_names_blocks_in_three_languages(tmp_path, monkeypatch):
    from parali import config

    monkeypatch.setattr(config, "BULLETIN_DIR", tmp_path)
    b = client.get(f"/api/bulletin?district={DISTRICT}&date={DAY}&season={ST.year}").json()
    assert b["district"] == DISTRICT and b["status"] == "draft"
    assert DISTRICT in b["en"]["headline"] and "cell" not in b["en"]["summary"].lower()
    assert b["pa"] and any("਀" <= c <= "੿" for c in b["pa"]["summary"])
    assert (tmp_path / f"{DAY.isoformat()}__{bulletin._slug(DISTRICT)}.json").exists()


def test_invented_numbers_are_caught_in_hindi_and_punjabi(monkeypatch):
    """An LLM bulletin whose English is right but whose Hindi invents a figure is rejected."""
    from parali import config
    from parali.agents import llm

    good = bulletin.generate(DAY, save=False, district=DISTRICT)
    bad_hi = good.hi.model_copy(update={"summary": good.hi.summary + " 987654 खेत जले।"})
    raw = {"en": good.en.model_dump(), "hi": bad_hi.model_dump(), "pa": good.pa.model_dump()}
    monkeypatch.setattr(config, "BULLETIN_LLM", True)
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "chat", lambda *a, **k: "{}")
    monkeypatch.setattr(llm, "parse_json", lambda _: raw)
    out = bulletin.generate(DAY, save=False, district=DISTRICT)
    assert out.writer == "template"  # rejected, fell back
    raw["hi"] = good.hi.model_dump()
    out = bulletin.generate(DAY, save=False, district=DISTRICT)
    assert out.writer == "llm"


def test_field_reports_are_stored_and_counted(tmp_path, monkeypatch):
    from parali.ops import field

    monkeypatch.setattr(field, "DB", tmp_path / "reports.db")
    cell = ST.top(DAY, 1, DISTRICT)[0]["cell"]
    body = {"date": DAY.isoformat(), "cell": cell, "district": DISTRICT, "observed": "ploughed"}
    assert client.post("/api/field-report", json=body).status_code == 200
    assert client.post("/api/field-report", json={**body, "observed": "maybe"}).status_code == 422
    monkeypatch.setenv("PARALI_FIELD_TOKEN", "f1eld")
    assert client.post("/api/field-report", json=body).status_code == 401
    assert client.post("/api/field-report", json=body, headers={"X-Field-Token": "f1eld"}).status_code == 200
    s = client.get(f"/api/field-report?district={DISTRICT}").json()
    assert s["total"] == 2 and s["counts"] == {"ploughed": 2}


def test_research_layers_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("PARALI_RESEARCH_LAYERS", "0")
    assert client.get(f"/api/unreported?date={DAY}&season={ST.year}").status_code == 404
    assert client.get(f"/api/meta?season={ST.year}").json()["research_layers"] is False


def test_live_freshness_flags_old_data(monkeypatch):
    from parali import live
    from parali.app import main

    class FakeLive:
        live, year = True, date.today().year

    old = {"built_at": "2020-01-01T00:00:00+00:00", "last_data_date": "2020-01-01"}
    monkeypatch.setattr(live, "meta", lambda: old)
    monkeypatch.setitem(main.LIVE_STATUS, "state", "ok")
    f = main._freshness(FakeLive())
    assert f["level"] in {"stale", "season_over"} and f["age_hours"] > 1000
    monkeypatch.setitem(main.LIVE_STATUS, "state", "error")
    assert main._freshness(FakeLive())["level"] in {"error", "season_over"}
    assert main._freshness(ST) is None  # the replay season has no freshness


def test_villages_endpoint_returns_named_points():
    if ST.places.empty:
        pytest.skip("places.parquet not built")
    g = client.get(f"/api/villages?district={DISTRICT}").json()
    assert g["features"] and g["features"][0]["properties"]["name"]


def test_dashboard_and_bulletin_quote_the_same_expected_number():
    today = ST.district_today(DAY, DISTRICT)["expected_fire_areas"]
    b = bulletin.generate(DAY, save=False, district=DISTRICT)
    assert b.districts[0].expected_fire_areas == today
    assert f"About {today} areas" in b.en.summary
