"""API tests against the committed demo data (no downloads needed)."""

import re

import pytest
from fastapi.testclient import TestClient

from parali.app.main import app

client = TestClient(app)


@pytest.fixture(scope="module")
def meta():
    return client.get("/api/meta").json()


def test_meta_lists_season_dates(meta):
    assert meta["season"] == 2025
    assert meta["default_date"] in meta["dates"]
    assert meta["metrics"]["test"]["pr_auc"] > meta["metrics"]["best_rule"]["pr_auc"]


def test_risk_returns_hexagons_with_probabilities(meta):
    data = client.get(f"/api/risk?date={meta['default_date']}&min_prob=0.05").json()
    assert data["features"]
    f = data["features"][0]
    assert f["geometry"]["type"] == "Polygon"
    assert 0.05 <= f["properties"]["prob"] <= 1


def test_top_cells_are_sorted_and_explained(meta):
    top = client.get(f"/api/top?date={meta['default_date']}&n=5").json()
    assert len(top) == 5
    detail = client.get(f"/api/cell/{top[0]['cell']}?date={meta['default_date']}").json()
    assert len(detail["reasons"]) == 3
    assert all(r["text"] for r in detail["reasons"])
    assert len(detail["history"]) == 14


def test_bad_inputs_are_rejected(meta):
    assert client.get("/api/risk?date=2020-01-01").status_code == 404
    assert client.get("/api/risk?date=not-a-date").status_code == 400
    assert client.get(f"/api/cell/abc?date={meta['default_date']}").status_code == 404


def test_dashboard_is_served():
    assert client.get("/").status_code == 200
    assert client.get("/static/js/main.js").status_code == 200


def test_bulletin_endpoint(meta, tmp_path, monkeypatch):
    from parali import config

    monkeypatch.setattr(config, "BULLETIN_DIR", tmp_path)
    b = client.get(f"/api/bulletin?date={meta['default_date']}").json()
    assert b["status"] == "draft" and b["districts"]
    url = f"/api/bulletin/approve?date={meta['default_date']}"
    body = {"official": "Test Officer"}
    monkeypatch.delenv("PARALI_APPROVE_TOKEN", raising=False)
    assert client.post(url, json=body).status_code == 403  # switched off without a token
    monkeypatch.setenv("PARALI_APPROVE_TOKEN", "s3cret")
    assert client.post(url, json=body).status_code == 401
    assert client.post(url, json=body, headers={"X-Approve-Token": "wrong"}).status_code == 401
    approved = client.post(url, json=body, headers={"X-Approve-Token": "s3cret"}).json()
    assert approved["status"] == "approved" and approved["approved_by"] == "Test Officer"


def test_season_timeline_covers_every_forecast_day(meta):
    rows = client.get("/api/season").json()
    assert [r["date"] for r in rows] == meta["dates"]
    assert all(r["fires"] >= 0 and r["expected_cells"] >= 0 for r in rows)
    assert sum(r["fires"] for r in rows) > 0


def test_page_uses_the_logo_and_every_brand_file_is_served():
    page = client.get("/").text
    files = set(re.findall(r"/static/brand/[\w.-]+", page))
    assert {"/static/brand/mark.svg", "/static/brand/wordmark.svg", "/static/brand/og.png"} <= files
    icons = [i["src"] for i in client.get("/static/brand/site.webmanifest").json()["icons"]]
    for path in [*files, *icons, "/favicon.ico"]:
        assert client.get(path).status_code == 200, path


def test_page_styles_and_scripts_are_checked_for_a_new_release():
    page = client.get("/")
    files = re.findall(r'(?:href|src)="(/static/[^"]+\.(?:css|js)[^"]*)"', page.text)
    assert len(files) >= 2
    for response in [page, *map(client.get, files)]:
        assert response.headers["cache-control"] == "no-cache"
    css = client.get("/static/style.css")
    again = client.get("/static/style.css", headers={"If-None-Match": css.headers["etag"]})
    assert again.status_code == 304  # unchanged files are not downloaded again
