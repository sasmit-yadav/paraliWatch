# Agents and MCP server

## Daily bulletin agents

District officers don't want a map of 2,455 hexagons every morning; they want "where should my
teams go today, and why". `parali/agents/bulletin.py` produces that with a three-step
[LangGraph](https://github.com/langchain-ai/langgraph) workflow:

```
monitor ──> analyst ──> writer ──> draft bulletin ──> official approves ──> shared
```

| Step | What it does | Uses an LLM? |
| --- | --- | --- |
| **monitor** | Reads the day's forecast per district and the fires detected in the last 6 days | No |
| **analyst** | Plans the focus: the 5 districts with the most expected fire cells; alert level (high / medium / low); trend (fires in the last 3 days vs the 3 before); top 2 cells per district with their SHAP reasons | No |
| **writer** | Writes headline, summary and 2-4 actions in **English and Hindi** as JSON | Yes, if configured; otherwise a template |

Design choices:

- **Facts come from code, words from the model.** The analyst computes every number. The writer
  only phrases them. Its output must validate against a Pydantic schema (`Text`, `Bulletin`), and
  every number it writes must exist in the analyst's facts (`bulletin.unsupported_numbers`). If either
  check fails, the bulletin falls back to the template, so a bad model output can never publish a
  wrong figure.
- **Template by default, LLM by choice.** We ran the writer with a small local model (Qwen2.5-1.5B,
  4-bit, llama.cpp). Its output passed the schema and number checks, yet the English contradicted
  the facts ("an expected increase ... a trend of falling fire incidents"), listed raw cell IDs, and
  the Hindi was largely meaningless (with Marathi words mixed in). Validation is not the same as
  quality. So the bulletin uses the template unless `PARALI_BULLETIN_LLM=1` is set, and LLM text
  must also pass `consistency_problems()`: the top district must be named, no raw cell IDs, no
  "rising/falling" claims the data doesn't support, and the Hindi must be mostly Devanagari. Use a
  strong model (for example a 70B model through an OpenAI-compatible API) if you enable it.
- **Human in the loop.** Bulletins are saved as `draft`. `POST /api/bulletin/approve` (or the
  Approve button in the dashboard) records who approved it and when.
- **Expected fire cells** = the sum of calibrated probabilities over a district's cells: the
  number of cells we expect to see at least one detected fire in the next 3 days.
- **Alert levels:** high if expected fire cells >= 10 or high-risk cells (top 10% that day) >= 20;
  medium if >= 3 or >= 5; otherwise low. These are simple, readable rules, not learned.

Run it: `python -m parali bulletin 2025-11-07`, or `GET /api/bulletin?date=2025-11-07`.

## District bulletins, Punjabi and the checks (December 2026)

- **One bulletin per district** (`?district=`): the analyst keeps that district's 5 riskiest
  areas, and the writer names their blocks and largest villages ("Khadur Sahib block (Khadur Sahib,
  Bharowal)"). The regional bulletin (top 5 districts) is unchanged.
- **Punjabi** (Gurmukhi) alongside English and Hindi, in the template and the LLM path.
- **Checks on every language.** The invented-number check used to read only the English text; it
  now reads all three. The script check (mostly Devanagari / Gurmukhi) ignores place names, which
  are in Latin script in every language. A test feeds an LLM answer whose Hindi invents a number
  and expects the template to be used instead.
- **Approval needs a shared code** (`PARALI_APPROVE_TOKEN`, header `X-Approve-Token`); without it
  set, approval is off. Approved bulletins are flagged when newer data arrives.
- **Daily push** (`parali/ops/notify.py`): each subscriber gets their district's approved bulletin
  in their language with the 5 riskiest areas and map links, by Telegram or email, from
  `python -m parali notify` or every day at `PARALI_NOTIFY_AT`. See the [user guide](USER_GUIDE.md).

## MCP server

**In plain words:** MCP is a standard way to give an AI assistant tools, like USB for AI. Without
it, an assistant asked "where is fire risk highest in Sangrur tomorrow?" can only guess; with this
server connected, it calls the forecast and answers from the model's real numbers. Officers who
will never learn a dashboard can ask in Hindi or Punjabi; an assistant with email or calendar tools
can combine them ("email the Sangrur DC today's high-risk villages").

The [Model Context Protocol](https://modelcontextprotocol.io) lets AI assistants call external
tools. `parali/agents/mcp_server.py` exposes Parali Watch as eight tools, so an assistant can answer
"which villages around Sangrur are likely to burn this week, and what should the officer do?"
using live project data instead of guessing.

| Tool | Returns |
| --- | --- |
| `available_dates` | First, last and default forecast dates |
| `get_risk(date, district, top_n)` | Highest-risk cells with probability and rank |
| `explain_cell(cell, date)` | Top 3 reasons, 14-day history, what happened next |
| `get_fires(date, days, district)` | Detected fire points |
| `district_summary(date)` | Expected fire cells and high-risk cells per district |
| `daily_bulletin(date, district)` | The agent-written bulletin (EN, HI, PA), regional or for one district |
| `delhi_smoke(date)` | Delhi PM2.5 (measured and modelled), crop fires' share as a low-high range, source districts, next 3 days |
| `unreported_burns(date)` | Possible unreported burns from Sentinel-2 in the study areas (places to check, not confirmed fires) |

Run over stdio: `python -m parali mcp`. Client configuration (for example a desktop AI assistant or an
IDE assistant):

```json
{
  "mcpServers": {
    "parali-watch": {
      "command": "uv",
      "args": ["run", "python", "-m", "parali", "mcp"],
      "cwd": "/path/to/paraliWatch"
    }
  }
}
```

On Windows with Claude Desktop (Settings -> Developer -> Edit Config), `--directory` is the
simplest form:

```json
{
  "mcpServers": {
    "parali-watch": {
      "command": "uv",
      "args": ["--directory", "C:\\path\\to\\ParaliWatch", "run", "python", "-m", "parali", "mcp"]
    }
  }
}
```

Questions to try: "Which 5 districts should officers focus on today, and why?", "Give me today's
Sangrur bulletin in Punjabi", "How much of Delhi's PM2.5 came from crop fires on 5 November?".

Built on the official MCP Python SDK (v2, `MCPServer`). `tests/test_agents.py` lists the tools
and calls `get_risk` in-process.
