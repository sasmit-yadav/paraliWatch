"""Village, block and tehsil names for every forecast cell, so the dashboard can say
"Patti block: villages A, B, C" instead of a hexagon id.

Source: village and sub-district boundaries for Punjab and Haryana from
github.com/datta07/INDIAN-SHAPEFILES (MIT licence; Survey of India / Census 2011 village codes
with LGD block names), pinned to one commit so the output is reproducible.

Each village polygon is reduced to a point inside it and snapped to the H3 cell it falls in.
Output: data/demo/places.parquet (one row per village; ~20k rows, about 1 MB). Both the replay
and the live season use the same grid, so one file serves both.

    python -m parali.pipeline.places
"""

from __future__ import annotations

import json
import logging
import re

import h3
import pandas as pd
from shapely.geometry import shape

from parali import config
from parali.pipeline.download import download

log = logging.getLogger(__name__)

COMMIT = "08490eaab1b9bb4b55addfb1d2c742586c8d22e0"
BASE = f"https://raw.githubusercontent.com/datta07/INDIAN-SHAPEFILES/{COMMIT}/STATES"
FILES = {
    "Punjab": f"{BASE}/PUNJAB/PUNJAB_VILLAGES.geojson",
    "Haryana": f"{BASE}/HARYANA/HARYANA_VILLAGES.geojson",
}
OUT = config.DEMO_DIR / "places.parquet"
# Census tags that are not part of the name: serial numbers "(237)", "(53/1)", "(239" and
# town or part markers "(Part)", "(NP)", "(MC + OG)". Alternative names "(Dhakaula)" stay.
CENSUS_NO = re.compile(
    r"\s*\((?:[^)]*\d[^)]*\)?|(?:part|np|ct|og|mc|r|m\.?\s*cl\.?)(?:\s*\+\s*\w+)*\))", re.IGNORECASE
)


def village_name(p: dict) -> str | None:
    """Census 2011 name without its serial number; else the Survey of India name, title-cased."""
    census = " ".join(CENSUS_NO.sub("", (p.get("vilname11") or "").strip()).split())
    if census:
        return census
    soi = (p.get("vilnam_soi") or "").strip()
    return soi.title() if soi else None


BLOCK_NO = re.compile(r"[-\s]*\d+$")


def clean(text: str | None) -> str | None:
    """'KHADUR-SAHIB-10' -> 'Khadur Sahib': drop the serial number some block names carry."""
    text = BLOCK_NO.sub("", (text or "").strip()).replace("-", " ").strip()
    text = " ".join(text.split())
    return (text.title() if text.isupper() or text.islower() else text) or None


def rows_from_geojson(collection: dict, state: str, cells: set[str]) -> list[dict]:
    out = []
    for feature in collection["features"]:
        p, geom = feature["properties"], feature.get("geometry")
        name = village_name(p)
        if not name or not geom:
            continue
        g = shape(geom)
        if g.is_empty:
            continue
        pt = g.representative_point()
        cell = h3.latlng_to_cell(pt.y, pt.x, config.H3_RES)
        if cell not in cells:
            continue
        out.append(
            {
                "cell": cell,
                "village": name,
                "block": clean(p.get("block_name")),
                "tehsil": clean(p.get("sdtname")),
                "census_district": clean(p.get("dtname")),
                "state": state,
                "lat": round(pt.y, 5),
                "lon": round(pt.x, 5),
                # rank villages inside a cell: bigger ones are the landmarks people know
                "area_ha": round(float(p.get("st_area(shape)") or 0) / 1e4, 1),
            }
        )
    return out


def build() -> pd.DataFrame:
    grid = pd.read_parquet(config.DEMO_DIR / "grid.parquet")
    cells = set(grid["cell"].astype(str))
    rows = []
    for state, url in FILES.items():
        path = download(url, config.RAW_DIR / "places" / url.rsplit("/", 1)[1])
        rows += rows_from_geojson(json.loads(path.read_text(encoding="utf-8")), state, cells)
    df = pd.DataFrame(rows).sort_values(["cell", "area_ha"], ascending=[True, False])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    log.info("places: %d villages in %d of %d cells -> %s", len(df), df["cell"].nunique(), len(cells), OUT)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build()
