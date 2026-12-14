"""Daily district bulletin written by a three-step agent workflow (LangGraph).

    monitor  -> reads today's forecast and the last 6 days of detected fires
    analyst  -> plans where to focus: ranks districts (or one district's areas), sets an alert
                level, gathers reasons and the blocks and villages of the riskiest areas
    writer   -> writes the bulletin in English, Hindi and Punjabi as validated JSON (LLM, or a template)

Two kinds: the regional bulletin (top 5 districts) and one bulletin per district, for that
district's officers, naming the blocks and villages to act on first.

A bulletin is saved as a draft; an official approves it before it is shared (human in the loop).
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date, datetime, timedelta, timezone
from typing import Literal, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, ValidationError

from parali import config
from parali.agents import llm
from parali.app.store import Store

log = logging.getLogger(__name__)
Level = Literal["high", "medium", "low"]


class CellNote(BaseModel):
    cell: str
    prob: float
    reasons: list[str]
    block: str | None = None
    villages: list[str] = []


class DistrictAlert(BaseModel):
    district: str
    state: str
    level: Level
    expected_fire_cells: float
    expected_fire_areas: int = 0  # the whole number shown everywhere (dashboard, bulletin)
    high_risk_cells: int
    fires_last_3d: int
    fires_prev_3d: int
    trend: Literal["rising", "falling", "steady"]
    top_cells: list[CellNote]


class Text(BaseModel):
    headline: str = Field(min_length=5, max_length=160)
    summary: str = Field(min_length=20, max_length=900)
    actions: list[str] = Field(min_length=1, max_length=5)


class Bulletin(BaseModel):
    date: date
    district: str | None = None  # None: the regional bulletin
    generated_at: str
    status: Literal["draft", "approved"] = "draft"
    approved_by: str | None = None
    approved_at: str | None = None
    writer: Literal["llm", "template"]
    districts: list[DistrictAlert]
    en: Text
    hi: Text
    pa: Text | None = None  # Punjabi (Gurmukhi); older saved bulletins have none


class State(TypedDict, total=False):
    date: date
    district: str | None
    observations: dict
    focus: list[DistrictAlert]
    bulletin: Bulletin


def _store(d: date) -> Store:
    from parali.app import seasons

    return seasons.for_date(d)


def monitor(state: State) -> State:
    s, d = _store(state["date"]), state["date"]
    fires = s.fires.merge(s.grid[["district"]], left_on="cell", right_index=True)
    last3 = fires[(fires["acq_date"] > d - timedelta(days=3)) & (fires["acq_date"] <= d)]
    prev3 = fires[(fires["acq_date"] > d - timedelta(days=6)) & (fires["acq_date"] <= d - timedelta(days=3))]
    return {
        "observations": {
            "summary": s.district_summary(d),
            "fires_last_3d": last3.groupby("district").size().to_dict(),
            "fires_prev_3d": prev3.groupby("district").size().to_dict(),
        }
    }


def _level(expected: float, high_cells: int) -> Level:
    if expected >= 10 or high_cells >= 20:
        return "high"
    if expected >= 3 or high_cells >= 5:
        return "medium"
    return "low"


def analyst(state: State, n_districts: int = 5, cells_per_district: int = 2) -> State:
    """Plan: focus on the districts expected to have the most fire cells, and explain why.
    For a district bulletin: that district only, with its 5 riskiest areas."""
    s, d, obs = _store(state["date"]), state["date"], state["observations"]
    focus = []
    day = s.day(d).merge(s.grid[["district"]], left_on="cell", right_index=True)
    rows = obs["summary"][:n_districts]
    if state.get("district"):
        rows = [r for r in obs["summary"] if r["district"] == state["district"]]
        cells_per_district = 5
    for row in rows:
        last, prev = (
            obs["fires_last_3d"].get(row["district"], 0),
            obs["fires_prev_3d"].get(row["district"], 0),
        )
        trend = (
            "rising" if last > 1.5 * max(prev, 1) else "falling" if prev > 1.5 * max(last, 1) else "steady"
        )
        cells = day[day["district"] == row["district"]].nlargest(cells_per_district, "raw")
        notes = []
        for cell in cells["cell"]:
            info = s.cell(cell, d)
            notes.append(
                CellNote(
                    cell=cell,
                    prob=round(info["prob"], 3),
                    reasons=[r["text"] for r in info["reasons"]],
                    block=info.get("block"),
                    villages=info.get("villages", [])[:3],
                )
            )
        focus.append(
            DistrictAlert(
                district=row["district"],
                state=row["state"],
                level=_level(row["expected_fire_cells"], row["high_risk_cells"]),
                expected_fire_cells=row["expected_fire_cells"],
                expected_fire_areas=row["expected_fire_areas"],
                high_risk_cells=row["high_risk_cells"],
                fires_last_3d=int(last),
                fires_prev_3d=int(prev),
                trend=trend,
                top_cells=notes,
            )
        )
    return {"focus": focus}


LEVEL_HI = {"high": "उच्च", "medium": "मध्यम", "low": "कम"}
TREND_HI = {"rising": "बढ़ रही हैं", "falling": "घट रही हैं", "steady": "स्थिर हैं"}
LEVEL_PA = {"high": "ਉੱਚ", "medium": "ਦਰਮਿਆਨਾ", "low": "ਘੱਟ"}
TREND_PA = {"rising": "ਵੱਧ ਰਹੀਆਂ ਹਨ", "falling": "ਘੱਟ ਰਹੀਆਂ ਹਨ", "steady": "ਸਥਿਰ ਹਨ"}


def _areas(f: DistrictAlert, block_word: str, n: int = 3) -> str:
    """'Patti block (Jhabal, Sohal)' for the riskiest areas, blocks not repeated."""
    seen, parts = set(), []
    for c in f.top_cells:
        if not c.block or c.block in seen:
            continue
        seen.add(c.block)
        names = ", ".join(c.villages[:2])
        parts.append(f"{c.block} {block_word}" + (f" ({names})" if names else ""))
        if len(parts) == n:
            break
    return "; ".join(parts)


def _villages(f: DistrictAlert, n: int = 4) -> str:
    out = []
    for c in f.top_cells:
        for v in c.villages[:2]:
            if v not in out:
                out.append(v)
    return ", ".join(out[:n])


def _template(d: date, focus: list[DistrictAlert]) -> tuple[Text, Text, Text]:
    top = focus[0]
    high = [f.district for f in focus if f.level == "high"]
    where = ", ".join(high or [top.district])
    en = Text(
        headline=f"Fire risk {top.level} in {top.district}; "
        f"{len(high)} district(s) on high alert for the next 3 days",
        summary=" ".join(
            f"{f.district} ({f.state}): {f.level} risk, "
            f"about {f.expected_fire_areas} areas likely to see fires; "
            f"{f.fires_last_3d} fires in the last 3 days ({f.trend})."
            for f in focus
        ),
        actions=[
            f"Send field teams and crop-residue machinery to the highest-risk areas in {where}.",
            "Contact village heads in the listed areas about in-situ and ex-situ alternatives to burning.",
            "Recheck the map tomorrow; risk is updated daily.",
        ],
    )
    hi = Text(
        headline=f"{top.district} में आग का जोखिम {LEVEL_HI[top.level]}; "
        f"अगले 3 दिनों के लिए {len(high)} ज़िले उच्च अलर्ट पर",
        summary=" ".join(
            f"{f.district}: जोखिम {LEVEL_HI[f.level]}, "
            f"लगभग {f.expected_fire_areas} क्षेत्रों में आग की संभावना; "
            f"पिछले 3 दिनों में {f.fires_last_3d} आग की घटनाएँ (घटनाएँ {TREND_HI[f.trend]})।"
            for f in focus
        ),
        actions=[
            f"{where} के सबसे अधिक जोखिम वाले क्षेत्रों में टीमें और फसल अवशेष मशीनें भेजें।",
            "सूचीबद्ध क्षेत्रों के ग्राम प्रधानों से पराली जलाने के विकल्पों के बारे में संपर्क करें।",
            "कल फिर से नक्शा देखें; जोखिम रोज़ अपडेट होता है।",
        ],
    )
    pa = Text(
        headline=f"{top.district} ਵਿੱਚ ਅੱਗ ਦਾ ਖ਼ਤਰਾ {LEVEL_PA[top.level]}; "
        f"ਅਗਲੇ 3 ਦਿਨਾਂ ਲਈ {len(high)} ਜ਼ਿਲ੍ਹੇ ਉੱਚ ਚੇਤਾਵਨੀ 'ਤੇ",
        summary=" ".join(
            f"{f.district}: ਖ਼ਤਰਾ {LEVEL_PA[f.level]}, "
            f"ਲਗਭਗ {f.expected_fire_areas} ਖੇਤਰਾਂ ਵਿੱਚ ਅੱਗ ਦੀ ਸੰਭਾਵਨਾ; "
            f"ਪਿਛਲੇ 3 ਦਿਨਾਂ ਵਿੱਚ {f.fires_last_3d} ਅੱਗਾਂ (ਘਟਨਾਵਾਂ {TREND_PA[f.trend]})।"
            for f in focus
        ),
        actions=[
            f"{where} ਦੇ ਸਭ ਤੋਂ ਵੱਧ ਖ਼ਤਰੇ ਵਾਲੇ ਖੇਤਰਾਂ ਵਿੱਚ ਟੀਮਾਂ ਅਤੇ ਫ਼ਸਲੀ ਰਹਿੰਦ-ਖੂੰਹਦ ਮਸ਼ੀਨਾਂ ਭੇਜੋ।",
            "ਸੂਚੀ ਵਾਲੇ ਖੇਤਰਾਂ ਦੇ ਸਰਪੰਚਾਂ ਨਾਲ ਪਰਾਲੀ ਸਾੜਨ ਦੇ ਬਦਲਾਂ ਬਾਰੇ ਗੱਲ ਕਰੋ।",
            "ਕੱਲ੍ਹ ਫਿਰ ਨਕਸ਼ਾ ਵੇਖੋ; ਖ਼ਤਰਾ ਰੋਜ਼ਾਨਾ ਅੱਪਡੇਟ ਹੁੰਦਾ ਹੈ।",
        ],
    )
    return en, hi, pa


def _district_template(d: date, f: DistrictAlert, high_areas: int) -> tuple[Text, Text, Text]:
    """One district's bulletin: its level, expected fires and the blocks and villages to act on."""
    exp = f.expected_fire_areas
    en = Text(
        headline=f"{f.district}: {f.level} fire risk for the next 3 days; {high_areas} high-risk area(s)",
        summary=(
            f"About {exp} areas of ~36 km2 in {f.district} are likely to see a fire in the next 3 days. "
            f"{f.fires_last_3d} fires were detected in the last 3 days ({f.trend})."
            + (f" Highest risk: {_areas(f, 'block')}." if _areas(f, "block") else "")
        ),
        actions=[
            f"Send field teams and crop-residue machines first to: {_areas(f, 'block') or f.district}.",
            f"Contact the village heads of {_villages(f) or 'the listed areas'} "
            "about in-situ and ex-situ alternatives to burning.",
            "Check the map again tomorrow; risk is updated daily.",
        ],
    )
    hi = Text(
        headline=f"{f.district}: अगले 3 दिनों में आग का जोखिम {LEVEL_HI[f.level]}; {high_areas} उच्च-जोखिम क्षेत्र",
        summary=(
            f"{f.district} में लगभग {exp} क्षेत्रों (हर एक ~36 वर्ग किमी) में अगले 3 दिनों में आग की संभावना है। "
            f"पिछले 3 दिनों में {f.fires_last_3d} आग की घटनाएँ दर्ज हुईं (घटनाएँ {TREND_HI[f.trend]})।"
            + (f" सबसे अधिक जोखिम: {_areas(f, 'ब्लॉक')}।" if _areas(f, "ब्लॉक") else "")
        ),
        actions=[
            f"फील्ड टीमें और फसल अवशेष मशीनें पहले यहाँ भेजें: {_areas(f, 'ब्लॉक') or f.district}।",
            f"{_villages(f) or 'सूचीबद्ध क्षेत्रों'} के ग्राम प्रधानों से पराली जलाने के विकल्पों पर बात करें।",
            "कल फिर से नक्शा देखें; जोखिम रोज़ अपडेट होता है।",
        ],
    )
    pa = Text(
        headline=f"{f.district}: ਅਗਲੇ 3 ਦਿਨਾਂ ਲਈ ਅੱਗ ਦਾ ਖ਼ਤਰਾ {LEVEL_PA[f.level]}; {high_areas} ਉੱਚ-ਖ਼ਤਰੇ ਵਾਲੇ ਖੇਤਰ",
        summary=(
            f"{f.district} ਵਿੱਚ ਲਗਭਗ {exp} ਖੇਤਰਾਂ (ਹਰੇਕ ~36 ਵਰਗ ਕਿਮੀ) ਵਿੱਚ ਅਗਲੇ 3 ਦਿਨਾਂ ਵਿੱਚ ਅੱਗ ਲੱਗਣ ਦੀ ਸੰਭਾਵਨਾ ਹੈ। "
            f"ਪਿਛਲੇ 3 ਦਿਨਾਂ ਵਿੱਚ {f.fires_last_3d} ਅੱਗਾਂ ਦਰਜ ਹੋਈਆਂ (ਘਟਨਾਵਾਂ {TREND_PA[f.trend]})।"
            + (f" ਸਭ ਤੋਂ ਵੱਧ ਖ਼ਤਰਾ: {_areas(f, 'ਬਲਾਕ')}।" if _areas(f, "ਬਲਾਕ") else "")
        ),
        actions=[
            f"ਫੀਲਡ ਟੀਮਾਂ ਅਤੇ ਫ਼ਸਲੀ ਰਹਿੰਦ-ਖੂੰਹਦ ਮਸ਼ੀਨਾਂ ਪਹਿਲਾਂ ਇੱਥੇ ਭੇਜੋ: {_areas(f, 'ਬਲਾਕ') or f.district}।",
            f"{_villages(f) or 'ਸੂਚੀ ਵਾਲੇ ਖੇਤਰਾਂ'} ਦੇ ਸਰਪੰਚਾਂ ਨਾਲ ਪਰਾਲੀ ਸਾੜਨ ਦੇ ਬਦਲਾਂ ਬਾਰੇ ਗੱਲ ਕਰੋ।",
            "ਕੱਲ੍ਹ ਫਿਰ ਨਕਸ਼ਾ ਵੇਖੋ; ਖ਼ਤਰਾ ਰੋਜ਼ਾਨਾ ਅੱਪਡੇਟ ਹੁੰਦਾ ਹੈ।",
        ],
    )
    return en, hi, pa


WRITER_PROMPT = (
    "You write a short daily bulletin for district agriculture officers about crop-residue fire risk. "
    "Use ONLY the facts in the JSON below. Copy numbers exactly. Say 'areas', never 'cells'; name blocks "
    "and villages from the facts when present. Return JSON: "
    '{{"en": {{"headline": str, "summary": str, "actions": [str]}}, '
    '"hi": {{"headline": str, "summary": str, "actions": [str]}}, '
    '"pa": {{"headline": str, "summary": str, "actions": [str]}}}}. '
    "Hindi must be natural Devanagari; Punjabi must be natural Gurmukhi. Summary at most 5 sentences; "
    "2-4 concrete actions.\n\nFacts:\n{facts}"
)


CELL_ID = re.compile(r"\b8[0-9a-f]{14}\b")
UP = re.compile(r"increas|rising|rise|surg|बढ़|ਵੱਧ ਰਹ", re.IGNORECASE)  # not "ਸਭ ਤੋਂ ਵੱਧ" (most)
DOWN = re.compile(r"decreas|falling|fall|declin|drop|घट|ਘੱਟ ਰਹ", re.IGNORECASE)


def _text(t: Text) -> str:
    return " ".join([t.headline, t.summary, *t.actions])


def _script_share(text: str, lo: str, hi: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(lo <= c <= hi for c in letters) / len(letters) if letters else 0.0


def consistency_problems(en: Text, hi: Text, focus: list[DistrictAlert], pa: Text | None = None) -> list[str]:
    """Checks a fluent but wrong bulletin would fail. Numbers are checked separately."""
    problems = []
    text_en, text_hi = _text(en), _text(hi)
    text_pa = _text(pa) if pa else ""
    # place names are written in Latin script in every language: leave them out of the script check
    names = {f.district for f in focus} | {f.state for f in focus}
    names |= {n for f in focus for c in f.top_cells for n in [c.block, *c.villages] if n}
    strip = (
        re.compile("|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))) if names else None
    )
    script_hi = strip.sub(" ", text_hi) if strip else text_hi
    script_pa = strip.sub(" ", text_pa) if strip else text_pa
    if focus[0].district.lower() not in (en.headline + " " + en.summary).lower():
        problems.append("top district missing from English headline/summary")
    if any(CELL_ID.search(t) for t in (text_en, text_hi, text_pa)):
        problems.append("raw cell IDs in text")
    trends = {f.trend for f in focus}
    for text in (text_en, text_hi, text_pa):
        if UP.search(text) and "rising" not in trends:
            problems.append("says fires are rising, but no district is rising")
        if DOWN.search(text) and "falling" not in trends:
            problems.append("says fires are falling, but no district is falling")
    if _script_share(script_hi, "\u0900", "\u097f") < 0.6:
        problems.append("Hindi text is not mostly Devanagari")
    if pa is not None and _script_share(script_pa, "\u0a00", "\u0a7f") < 0.6:
        problems.append("Punjabi text is not mostly Gurmukhi")
    return problems


NUMBER = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)")
DIGITS = re.compile(r"\d+")
HINDI_DIGITS = str.maketrans("०१२३४५६७८९੦੧੨੩੪੫੬੭੮੯", "01234567890123456789")  # Devanagari, Gurmukhi


def unsupported_numbers(text: str, facts: str) -> set[str]:
    """Numbers in the written bulletin that are not in the facts it was given (an LLM must not
    invent figures). Every digit group in the facts counts, so "0.42" also allows "42"."""

    def numbers(t: str) -> set[str]:
        return {m.replace(",", "") for m in NUMBER.findall(t.translate(HINDI_DIGITS))}

    allowed = numbers(facts) | set(DIGITS.findall(facts))
    return {n for n in numbers(text) if n not in allowed}


def writer(state: State) -> State:
    d, focus, district = state["date"], state["focus"], state.get("district")
    facts = json.dumps([f.model_dump() for f in focus], ensure_ascii=False)
    used = "template"
    if district:
        high_areas = _store(d).district_today(d, district)["high"]
        en, hi, pa = _district_template(d, focus[0], high_areas)
        facts = json.dumps(
            {"high_risk_areas": high_areas, "area_km2": 36, "days": 3, "district": focus[0].model_dump()},
            ensure_ascii=False,
        )
    else:
        en, hi, pa = _template(d, focus)
    if config.BULLETIN_LLM and llm.available():
        try:
            raw = llm.parse_json(
                llm.chat(
                    [{"role": "user", "content": WRITER_PROMPT.format(facts=facts)}],
                    max_tokens=1400,
                    json_mode=True,
                    purpose="bulletin",
                )
            )
            cand = {k: Text.model_validate(raw[k]) for k in ("en", "hi", "pa")}
            problems = consistency_problems(cand["en"], cand["hi"], focus, cand["pa"])
            # every language is checked for invented figures, not only English
            for k, t in cand.items():
                if unsupported_numbers(_text(t), facts):
                    problems.append(f"numbers not in the facts ({k})")
            if not problems:
                en, hi, pa, used = cand["en"], cand["hi"], cand["pa"], "llm"
            else:
                log.info("Bulletin LLM output rejected (%s); using template", "; ".join(problems))
        except (llm.LLMUnavailable, ValueError, KeyError, ValidationError) as exc:
            log.info("Bulletin LLM unavailable or invalid (%s); using template", exc)
    bulletin = Bulletin(
        date=d,
        district=district,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        writer=used,
        districts=focus,
        en=en,
        hi=hi,
        pa=pa,
    )
    return {"bulletin": bulletin}


def workflow():
    g = StateGraph(State)
    g.add_node("monitor", monitor)
    g.add_node("analyst", analyst)
    g.add_node("writer", writer)
    g.set_entry_point("monitor")
    g.add_edge("monitor", "analyst")
    g.add_edge("analyst", "writer")
    g.add_edge("writer", END)
    return g.compile()


def _slug(district: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", district.lower()).strip("-")


def path_for(d: date, district: str | None = None):
    name = d.isoformat() + (f"__{_slug(district)}" if district else "")
    return config.BULLETIN_DIR / f"{name}.json"


def generate(d: date, save: bool = True, district: str | None = None) -> Bulletin:
    bulletin = workflow().invoke({"date": d, "district": district})["bulletin"]
    if save:
        config.BULLETIN_DIR.mkdir(parents=True, exist_ok=True)
        path_for(d, district).write_text(bulletin.model_dump_json(indent=1), encoding="utf-8")
    return bulletin


def load(d: date, district: str | None = None) -> Bulletin | None:
    p = path_for(d, district)
    if not p.exists():
        return None
    b = Bulletin.model_validate_json(p.read_text(encoding="utf-8"))
    return b if b.pa is not None or b.status == "approved" else None  # regenerate pre-Punjabi drafts


def approve(d: date, official: str, district: str | None = None) -> Bulletin:
    bulletin = load(d, district) or generate(d, district=district)
    bulletin.status, bulletin.approved_by = "approved", official
    bulletin.approved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path_for(d, district).write_text(bulletin.model_dump_json(indent=1), encoding="utf-8")
    return bulletin
