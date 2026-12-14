"""Command line: python -m parali <command>; run `python -m parali --help` for the list."""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from parali import config

PANEL = config.PROCESSED_DIR / "panel.parquet"


def cmd_data(args) -> None:
    from parali.forecast.features import build_panel
    from parali.pipeline import build

    build.run(force=args.force)
    build_panel(build.load_fires(), build.load_weather(), build.step_grid()).to_parquet(PANEL, index=False)
    logging.info("Feature table written to %s", PANEL)


def cmd_train(args) -> None:
    from parali.forecast import export, report, train
    from parali.pipeline import build

    out = train.run(pd.read_parquet(PANEL))
    fires = build.load_fires()
    counts = pd.to_datetime(fires["acq_date"]).dt.year.value_counts().sort_index()
    report.write(out["results"], counts)
    export.run(out["booster"], out["test"])
    logging.info("Model, eval/RESULTS.md and demo files written")


def cmd_live(args) -> None:
    import json

    from parali import live

    print(json.dumps(live.refresh(), indent=2))


def cmd_smoke(args) -> None:
    import json

    from parali.smoke import model

    print(json.dumps(model.run()["seasons"], indent=2))


def cmd_unreported(args) -> None:
    import json

    from parali.detect import hidden

    start, end = config.season_bounds(args.year)
    if args.action == "fetch":  # Sentinel-2 images of the study areas for one season (~8 min each)
        for area in hidden.AREAS:
            hidden.fetch(config.SENTINEL_DIR, area, args.year, start.isoformat(), end.isoformat())
    else:
        print(json.dumps(hidden.train(config.SENTINEL_DIR, args.year), indent=2))


def cmd_drift(args) -> None:
    from parali.ops import drift

    drift.run(args.seasons or [2024, 2025])
    logging.info("Report written to %s", drift.OUT / "REPORT.md")


def cmd_track(args) -> None:
    import json

    from parali.ops import tracking

    print(json.dumps(tracking.backfill(force=args.force), indent=2))


def cmd_bulletin(args) -> None:
    from datetime import date

    from parali.agents import bulletin

    b = bulletin.generate(date.fromisoformat(args.date))
    print(b.en.headline)
    print(b.hi.headline)
    logging.info("Saved to %s", bulletin.path_for(b.date))


def cmd_notify(args) -> None:
    import json
    from datetime import date

    from parali.ops import notify

    d = date.fromisoformat(args.date) if args.date else None
    print(json.dumps(notify.send_daily(d, dry_run=args.dry_run), indent=2, ensure_ascii=False))


def cmd_mcp(args) -> None:
    from parali.agents.mcp_server import main as run_mcp

    run_mcp()


def cmd_serve(args) -> None:
    import uvicorn

    uvicorn.run("parali.app.main:app", host=args.host, port=args.port, reload=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="parali", description="Parali Watch command line")
    sub = parser.add_subparsers(dest="command", required=True)
    p_data = sub.add_parser("data", help="download sources and build the feature table")
    p_data.add_argument("--force", action="store_true", help="rebuild even if cached")
    sub.add_parser("train", help="train, evaluate and export demo files")
    p_serve = sub.add_parser("serve", help="run the dashboard and API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_bul = sub.add_parser("bulletin", help="write the district bulletin for a date")
    p_bul.add_argument("date")
    sub.add_parser("mcp", help="run the MCP server over stdio")
    p_not = sub.add_parser("notify", help="send each subscriber their district bulletin (Telegram, email)")
    p_not.add_argument("--date", help="YYYY-MM-DD (default: the latest day)")
    p_not.add_argument("--dry-run", action="store_true", help="print the messages instead of sending")
    sub.add_parser("live", help="rebuild the live season from today's satellite data (needs FIRMS_MAP_KEY)")
    sub.add_parser("smoke", help="train and evaluate the Delhi smoke model, export the replay season")
    p_unr = sub.add_parser("unreported", help="possible unreported burns: fetch Sentinel-2 images or train")
    p_unr.add_argument("action", choices=["fetch", "train"])
    p_unr.add_argument("--year", type=int, default=2025)
    p_drift = sub.add_parser("drift", help="drift report: new seasons vs the training seasons")
    p_drift.add_argument("seasons", nargs="*", type=int)
    p_track = sub.add_parser("track", help="log all recorded experiments to MLflow (needs the 'ops' group)")
    p_track.add_argument("--force", action="store_true", help="log again even if already done")
    p_all = sub.add_parser("all", help="data + train")
    p_all.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config.ensure_dirs()
    if args.command == "data":
        cmd_data(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "serve":
        cmd_serve(args)
    elif args.command == "bulletin":
        cmd_bulletin(args)
    elif args.command == "mcp":
        cmd_mcp(args)
    elif args.command == "notify":
        cmd_notify(args)
    elif args.command == "live":
        cmd_live(args)
    elif args.command == "smoke":
        cmd_smoke(args)
    elif args.command == "unreported":
        cmd_unreported(args)
    elif args.command == "drift":
        cmd_drift(args)
    elif args.command == "track":
        cmd_track(args)
    elif args.command == "all":
        cmd_data(args)
        cmd_train(args)


if __name__ == "__main__":
    main()
