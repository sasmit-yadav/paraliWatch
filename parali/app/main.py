"""FastAPI app: JSON API for the forecast plus the map dashboard at /."""

from __future__ import annotations

import hmac
import json
import os
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from functools import lru_cache

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from parali import __version__, config
from parali.app import seasons
from parali.app.store import LEVELS, Store
from parali.ops import field

STATIC = config.ROOT / "parali" / "app" / "static"


LIVE_STATUS: dict = {"state": "off", "error": None}


def _live_updates() -> None:
    """With FIRMS_MAP_KEY set: rebuild the live season now if it is stale, then every few hours
    (PARALI_LIVE_REFRESH_HOURS, default 3). Runs in the background; the app serves meanwhile."""
    import logging
    import os
    import threading
    import time

    from parali import live

    if not live.available() or os.environ.get("PARALI_LIVE", "1") != "1":
        LIVE_STATUS["state"] = "off (set FIRMS_MAP_KEY in .env)" if not live.available() else "off"
        return

    def loop() -> None:
        while True:
            if live.stale():
                LIVE_STATUS.update(state="updating", error=None)
                try:
                    live.refresh_in_child()
                    LIVE_STATUS["state"] = "ok"
                except Exception as exc:  # network or data problems: keep serving the last build
                    logging.getLogger(__name__).warning("live refresh failed: %s", exc)
                    LIVE_STATUS.update(state="error", error=str(exc)[:300])
            else:
                LIVE_STATUS["state"] = "ok"
            # check every 10 minutes (a rebuild only runs when the data is stale); after a failure wait
            # an hour, e.g. in the first week of a season, when there is nothing to forecast from yet
            time.sleep(3600 if LIVE_STATUS["state"] == "error" else 600)

    threading.Thread(target=loop, daemon=True).start()


@asynccontextmanager
async def lifespan(_: FastAPI):
    from parali.ops import notify

    _live_updates()
    notify.start_scheduler()  # only with PARALI_NOTIFY_AT set
    yield


app = FastAPI(
    title="Parali Watch API",
    version=__version__,
    description="Next-3-day crop-residue fire risk for Punjab and Haryana, with reasons.",
    lifespan=lifespan,
)
store = seasons.REPLAY  # kept for code that wants the replay season directly
# Compress JSON: one day's risk map is ~500 KB of GeoJSON and shrinks about 8x.
app.add_middleware(GZipMiddleware, minimum_size=1000)

# The replay season never changes while the app runs, so browsers may reuse these responses.
# Live data changes with each rebuild: the dashboard adds ?v=<build time> so a new build gets new
# URLs; live requests without it are only cached briefly. /api/meta is never cached (it announces
# new builds).
CACHEABLE = (
    "/static/",
    "/api/risk",
    "/api/fires",
    "/api/top",
    "/api/season",
    "/api/districts",
    "/api/cell/",
    "/api/district-summary",
    "/api/smoke",
    "/api/unreported",
    "/api/district-list",
    "/api/district-today",
    "/api/track-record",
    "/api/villages",
)


def _token_ok(expected_env: str, given: str | None) -> bool:
    """Shared-secret check for actions that must not be open to the whole internet."""
    expected = os.environ.get(expected_env, "")
    return bool(expected) and given is not None and hmac.compare_digest(expected, given)


def research_layers() -> bool:
    """Possible unreported burns can be read as accusations against farmers (ploughed fields look
    similar). Public deployments set PARALI_RESEARCH_LAYERS=0 to hide them."""
    return os.environ.get("PARALI_RESEARCH_LAYERS", "1") == "1"


@app.middleware("http")
async def cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.method == "GET" and response.status_code == 200:
        path = request.url.path
        if path == "/" or (path.startswith("/static/") and path.endswith((".css", ".js"))):
            # The page, its styles and its scripts must come from the same release. Browsers keep
            # them but ask first (ETag), or a new page is drawn with last hour's styles.
            response.headers["Cache-Control"] = "no-cache"
        elif path.startswith(CACHEABLE):
            response.headers.setdefault("Cache-Control", f"public, max-age={_max_age(request)}")
    return response


def _max_age(request: Request) -> int:
    q = request.query_params
    if "v" in q or q.get("season") == str(seasons.REPLAY.year) or request.url.path.startswith("/static/"):
        return 3600
    return 120 if seasons.live_store() is not None else 3600


def _season(season: int | None) -> Store:
    try:
        return seasons.get(season)
    except KeyError as exc:
        raise HTTPException(404, f"no data for season {season}") from exc


def _district(st: Store, district: str | None) -> str | None:
    if district and not st.has_district(district):
        raise HTTPException(404, f"unknown district: {district}")
    return district or None


def _freshness(st: Store) -> dict | None:
    """Live season only: how old the data is and whether the last rebuild worked, so the
    dashboard can warn before anyone acts on stale risk."""
    from parali import live

    if not st.live:
        return None
    m = live.meta() or {}
    built = m.get("built_at")
    age_h = None
    if built:
        age_h = round((datetime.now(timezone.utc) - datetime.fromisoformat(built)).total_seconds() / 3600, 1)
    _, season_end = config.season_bounds(st.year)
    in_season = date.today() <= season_end
    if LIVE_STATUS.get("state") == "error":
        level = "error"
    elif age_h is not None and age_h > 2 * config.LIVE_REFRESH_HOURS + 1:
        level = "stale"
    else:
        level = "ok"
    return {
        "level": level if in_season else "season_over",
        "built_at": built,
        "last_data_date": m.get("last_data_date"),
        "age_hours": age_h,
        "refresh": LIVE_STATUS.get("state"),
        "error": LIVE_STATUS.get("error"),
        "in_season": in_season,
        "season_end": season_end.isoformat(),
    }


def _parse_day(value: str | None, st: Store | None = None) -> date:
    st = st or seasons.get()
    if value is None:
        return st.default_date()
    try:
        d = date.fromisoformat(value)
    except ValueError as exc:
        raise HTTPException(400, "date must be YYYY-MM-DD") from exc
    if d not in set(st.dates):
        raise HTTPException(404, f"no forecast for {d}; available {st.dates[0]} to {st.dates[-1]}")
    return d


@lru_cache(maxsize=1)
def _metrics() -> dict:
    path = config.EVAL_DIR / "metrics.json"
    if not path.exists():
        return {}
    m = json.loads(path.read_text(encoding="utf-8"))
    return {"test": m["model_uncalibrated"], "best_rule": m["baselines"]["neighbourhood_3d"]}


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/api/live/status")
def live_status() -> dict:
    """Live mode: is it on, when was it last rebuilt, up to which day is the satellite data."""
    from parali import live

    m = live.meta() or {}
    return {**LIVE_STATUS, "built_at": m.get("built_at"), "last_data_date": m.get("last_data_date")}


@app.get("/api/meta")
def meta(season: int | None = None) -> dict:
    """The served season (live if available unless ?season= picks one), its dates and accuracy."""
    from parali import live

    st = _season(season)
    out = {
        "mode": "live" if st.live else "replay",
        "season": st.year,
        "seasons": seasons.available(),
        "dates": [d.isoformat() for d in st.dates],
        "default_date": st.default_date().isoformat(),
        "horizon_days": config.HORIZON_DAYS,
        "bbox": config.BBOX,
        "metrics": _metrics(),
        "freshness": _freshness(st),
        "approval_enabled": bool(os.environ.get("PARALI_APPROVE_TOKEN")),
        "research_layers": research_layers(),
        "levels": {name: floor for name, floor in LEVELS},
        "basemap": {"tiles": config.BASEMAP_TILES, "attribution": config.BASEMAP_ATTRIBUTION},
    }
    if st.live:
        m = live.meta() or {}
        out["live"] = {k: m.get(k) for k in ("built_at", "last_data_date", "last_complete_outcome", "source")}
        out["metrics"] = (
            {
                "test": m["metrics"]["model"],
                "best_rule": m["metrics"]["best_rule"],
                "days_scored": m["metrics"]["days_scored"],
            }
            if m.get("metrics")
            else {}
        )
    return out


@app.get("/api/risk")
def risk(
    date: str | None = None, min_prob: float = Query(0.0, ge=0, le=1), season: int | None = None
) -> dict:
    st = _season(season)
    return st.risk_geojson(_parse_day(date, st), min_prob)


@app.get("/api/fires")
def fires(date: str | None = None, days: int = Query(1, ge=1, le=7), season: int | None = None) -> dict:
    st = _season(season)
    return st.fires_geojson(_parse_day(date, st), days)


@app.get("/api/season")
def season_timeline(season: int | None = None) -> list[dict]:
    """Per-day totals for the whole season: fires detected, expected fire cells, high-risk cells."""
    return _season(season).season


@app.get("/api/top")
def top(
    date: str | None = None,
    n: int = Query(10, ge=1, le=100),
    season: int | None = None,
    district: str | None = None,
) -> list[dict]:
    """Highest-risk areas, region-wide or in one district, with their block and villages."""
    st = _season(season)
    return st.top(_parse_day(date, st), n, _district(st, district))


@app.get("/api/district-list")
def district_list() -> list[dict]:
    """Districts for the picker: name, state, bounding box, number of areas."""
    return store.district_index


@app.get("/api/district-today")
def district_today(district: str | None = None, date: str | None = None, season: int | None = None) -> dict:
    """Today's numbers for one district, or the whole study area without ?district=."""
    st = _season(season)
    return st.district_today(_parse_day(date, st), _district(st, district))


@app.get("/api/track-record")
def track_record(
    date: str | None = None,
    season: int | None = None,
    district: str | None = None,
    days: int = Query(7, ge=1, le=30),
) -> dict:
    """Of the areas flagged in the last few days whose outcome is known, how many burned."""
    st = _season(season)
    return st.track_record(_parse_day(date, st), _district(st, district), days)


@app.get("/api/villages")
def villages(district: str) -> dict:
    """Village points with names in a district, for map labels."""
    return store.villages_geojson(_district(store, district))


@app.get("/api/cell/{cell}")
def cell(cell: str, date: str | None = None, season: int | None = None) -> dict:
    st = _season(season)
    out = st.cell(cell, _parse_day(date, st))
    if out is None:
        raise HTTPException(404, "cell not in study area")
    return out


@app.get("/api/districts")
def districts() -> dict:
    return store.districts


@app.get("/api/district-summary")
def district_summary(date: str | None = None, season: int | None = None) -> list[dict]:
    st = _season(season)
    return st.district_summary(_parse_day(date, st))


@app.get("/api/unreported")
def unreported(date: str | None = None, season: int | None = None) -> dict:
    """Possible unreported burns near a date: places in the study areas that look freshly burned on
    Sentinel-2 but had no VIIRS fire nearby. Candidates to check, not confirmed fires."""
    if not research_layers():
        raise HTTPException(404, "research layers are switched off on this server")
    st = _season(season)
    from parali.detect.hidden import AREAS, BOX

    out = st.unreported_geojson(_parse_day(date, st))
    out["areas"] = [{"name": k, "bbox": [x, y, x + BOX, y + BOX]} for k, (x, y) in AREAS.items()]
    return out


@app.get("/api/smoke")
def smoke(date: str | None = None, season: int | None = None) -> dict:
    """Delhi's PM2.5 that day (measured and modelled), the share added by crop fires as a low-high
    range, the districts the smoke came from, the next 3 days, and the season's daily series."""
    st = _season(season)
    d = _parse_day(date, st)
    out = st.smoke_day(d)
    if out is None:
        raise HTTPException(404, "No smoke estimate for this date (run: python -m parali smoke)")
    return {**out, "test": _smoke_metrics()}


@lru_cache(maxsize=1)
def _smoke_metrics() -> dict:
    path = config.EVAL_DIR / "smoke" / "metrics.json"
    if not path.exists():
        return {}
    m = json.loads(path.read_text(encoding="utf-8"))["seasons"]["2025"]
    keys = ("season_average", "weather_only", "weather_and_fires", "yesterday_measured")
    shares = {"share_low": m["fire_share_low"], "share_high": m["fire_share_high"]}
    return {k: m[k]["mae"] for k in keys} | shares


@app.get("/api/bulletin")
def get_bulletin(date: str | None = None, season: int | None = None, district: str | None = None) -> dict:
    """The agent-written bulletin for a date: regional, or for one district (?district=).
    Generated on first request and saved as a draft. Live-season drafts are rewritten after each
    data refresh; approved bulletins are kept, flagged when the data has changed since approval."""
    from parali import live
    from parali.agents import bulletin

    st = _season(season)
    d = _parse_day(date, st)
    district = _district(st, district)
    b = bulletin.load(d, district)
    built = (live.meta() or {}).get("built_at") if st.live else None
    if b is None or (built and b.status == "draft" and b.generated_at < built):
        b = bulletin.generate(d, district=district)
    out = b.model_dump(mode="json")
    out["data_changed_since_approval"] = bool(
        built and b.status == "approved" and b.approved_at and b.approved_at < built
    )
    return out


class Approval(BaseModel):
    official: str = Field(min_length=2, max_length=80)


@app.post("/api/bulletin/approve")
def approve_bulletin(
    a: Approval,
    date: str | None = None,
    season: int | None = None,
    district: str | None = None,
    x_approve_token: str | None = Header(default=None),
) -> dict:
    """Human in the loop: an official approves the draft before it is shared. Needs the shared
    PARALI_APPROVE_TOKEN (header X-Approve-Token); without it set, approval is switched off."""
    from parali.agents import bulletin

    if not os.environ.get("PARALI_APPROVE_TOKEN"):
        raise HTTPException(403, "approval is switched off on this server (set PARALI_APPROVE_TOKEN)")
    if not _token_ok("PARALI_APPROVE_TOKEN", x_approve_token):
        raise HTTPException(401, "wrong or missing approval code")
    st = _season(season)
    d = _parse_day(date, st)
    return bulletin.approve(d, a.official, _district(st, district)).model_dump(mode="json")


@app.post("/api/field-report")
def field_report(r: field.Report, x_field_token: str | None = Header(default=None)) -> dict:
    """A team reports what it found in an area (burning, harvested, ploughed, ...). If
    PARALI_FIELD_TOKEN is set, reports need it (header X-Field-Token)."""
    if os.environ.get("PARALI_FIELD_TOKEN") and not _token_ok("PARALI_FIELD_TOKEN", x_field_token):
        raise HTTPException(401, "wrong or missing field code")
    if not store.has_district(r.district):
        raise HTTPException(404, f"unknown district: {r.district}")
    return {"id": field.add(r)}


@app.get("/api/field-report")
def field_reports(district: str | None = None) -> dict:
    return field.summary(_district(store, district))


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> FileResponse:
    return FileResponse(STATIC / "brand" / "favicon.ico")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})
