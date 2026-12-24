"""Draw docs/images/evening_fires.svg from eval/geostationary/season_<year>.json.

    python -m parali.detect.geostationary_chart

One small chart per year: how the large-fire pixels seen between 12:00 and 18:00 are spread over the
hours, with the time of the daytime VIIRS passes behind the bars. Plain SVG, so no plotting library.
"""

from __future__ import annotations

import json

from parali import config

OUT = config.EVAL_DIR / "geostationary"
IMAGE = config.EVAL_DIR.parent / "docs" / "images" / "evening_fires.svg"
HOURS = range(12, 18)
VIIRS_PASS = (12 + 50 / 60, 14.5)  # S-NPP and NOAA-20 daytime passes over the study area, IST
BAR, INK, MUTED, GRID, BAND = "#257de0", "#191919", "#666666", "#e7e7e7", "#f1f1f1"
PANEL_W, GAP, LEFT, TOP, HEIGHT = 250, 34, 48, 128, 190
STEP = PANEL_W / len(HOURS)


def shares(season: dict) -> list[float]:
    """Percent of the cloud-corrected large-fire pixels per image that falls in each hour."""
    per_image = [season["per_image_by_hour_ist"]["season"][str(h)] for h in HOURS]
    total = sum(per_image)
    return [100 * v / total if total else 0.0 for v in per_image]


def _text(x, y, s, size=12, fill=MUTED, anchor="middle", weight=400) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>'
    )


def _bar(x, top, base, w=22) -> str:
    r = min(4, base - top)
    return (
        f'<path fill="{BAR}" d="M{x:.1f},{base}V{top + r:.1f}q0,-{r:.1f} {r:.1f},-{r:.1f}'
        f'h{w - 2 * r:.1f}q{r:.1f},0 {r:.1f},{r:.1f}V{base}z"/>'
    )


def panel(x0: float, season: dict, first: bool) -> list[str]:
    base = TOP + HEIGHT
    values = shares(season)
    a, b = ((h - HOURS[0]) * STEP + x0 for h in VIIRS_PASS)
    out = [
        _text(x0, TOP - 32, season["year"], 15, INK, "start", 600),
        _text(
            x0 + 44,
            TOP - 32,
            f"{season['all_61_days']['evening_share'][0]:.0%} after 15:00",
            13,
            MUTED,
            "start",
        ),
        f'<rect x="{a:.1f}" y="{TOP}" width="{b - a:.1f}" height="{HEIGHT}" fill="{BAND}"/>',
        _text((a + b) / 2, TOP + 16, "VIIRS", 11),
        _text((a + b) / 2, TOP + 30, "passes", 11),
    ]
    for pct in (0, 25, 50, 75, 100):
        y = base - HEIGHT * pct / 100
        out.append(f'<line x1="{x0}" x2="{x0 + PANEL_W}" y1="{y}" y2="{y}" stroke="{GRID}"/>')
        if first:
            out.append(_text(x0 - 8, y + 4, f"{pct}%", 11, MUTED, "end"))
    peak = max(range(len(values)), key=values.__getitem__)
    for i, v in enumerate(values):
        mid = x0 + (i + 0.5) * STEP
        if v > 0:
            out.append(_bar(mid - 11, base - HEIGHT * v / 100, base))
        if i == peak:
            out.append(_text(mid, base - HEIGHT * v / 100 - 7, f"{v:.0f}%", 12, INK, weight=600))
    out += [_text(x0 + i * STEP, base + 18, str(h), 11) for i, h in enumerate([*HOURS, 18])]
    return out


def draw(seasons: list[dict]) -> str:
    n = len(seasons)
    width = LEFT + n * PANEL_W + (n - 1) * GAP + 28
    height = TOP + HEIGHT + 62
    each = ", ".join(f"{s['all_61_days']['evening_share'][0]:.0%} in {s['year']}" for s in seasons)
    body = [
        _text(LEFT, 30, "Large crop fires moved past the daytime VIIRS passes", 18, INK, "start", 600),
        _text(
            LEFT,
            52,
            "Share of large-fire pixels seen by the GK2A satellite in each hour, 12:00-18:00 IST, "
            "October-November",
            13,
            MUTED,
            "start",
        ),
    ]
    for i, s in enumerate(seasons):
        body += panel(LEFT + i * (PANEL_W + GAP), s, i == 0)
    body.append(
        _text(
            LEFT,
            height - 14,
            "Fires above ~55 MW only, north of 28.4 N, corrected for cloud.",
            11,
            MUTED,
            "start",
        )
    )
    alt = f"Share of large-fire pixels seen after 15:00: {each}."
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" role="img" aria-label="{alt}" '
        'font-family="Segoe UI, Helvetica, Arial, sans-serif">'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>{"".join(body)}</svg>\n'
    )


def main() -> None:
    files = sorted(OUT.glob("season_20??.json"))
    IMAGE.write_text(draw([json.loads(f.read_text(encoding="utf-8")) for f in files]), encoding="utf-8")


if __name__ == "__main__":
    main()
