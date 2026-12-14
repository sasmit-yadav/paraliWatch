"""Field reports: what a team found when it visited a flagged area.

This is the feedback loop the forecast was missing. Each report is ground truth for one area on
one day (burning, burned already, harvested, ploughed, standing crop, nothing found). Over a season
they show officials' own hit rate, and they are the labels the unreported-burns model needs
(burned vs ploughed) to measure its precision.

Stored in SQLite at data/ops/field_reports.db (not committed).
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

from parali import config

Observed = Literal["burning", "burned", "harvested", "ploughed", "standing", "nothing"]
DB = config.OPS_DIR / "field_reports.db"


class Report(BaseModel):
    date: date
    cell: str = Field(pattern=r"^8[0-9a-f]{14}$")
    district: str = Field(min_length=2, max_length=60)
    observed: Observed
    village: str | None = Field(default=None, max_length=80)
    note: str | None = Field(default=None, max_length=500)
    reporter: str | None = Field(default=None, max_length=80)


def _connect() -> sqlite3.Connection:
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute(
        """create table if not exists reports (
            id integer primary key, created_at text, date text, cell text, district text,
            observed text, village text, note text, reporter text)"""
    )
    return con


def add(r: Report) -> int:
    with closing(_connect()) as con, con:
        cur = con.execute(
            "insert into reports (created_at, date, cell, district, observed, village, note, reporter) "
            "values (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                r.date.isoformat(),
                r.cell,
                r.district,
                r.observed,
                r.village,
                r.note,
                r.reporter,
            ),
        )
        return int(cur.lastrowid)


def summary(district: str | None = None) -> dict:
    """Counts by what was found, for a district or everywhere, and the latest reports."""
    where, args = ("where district = ?", (district,)) if district else ("", ())
    with closing(_connect()) as con:
        counts = dict(con.execute(f"select observed, count(*) from reports {where} group by observed", args))
        latest = [
            dict(zip(("date", "cell", "district", "observed", "village", "created_at"), row, strict=True))
            for row in con.execute(
                f"select date, cell, district, observed, village, created_at from reports {where} "
                "order by id desc limit 20",
                args,
            )
        ]
    return {"district": district, "total": sum(counts.values()), "counts": counts, "latest": latest}
