from __future__ import annotations

import argparse
import signal
import sys
from datetime import datetime

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from application.settings import get_settings
from application.ingest_abstracts import ingest_recent_abstracts


def run_ingest(days_override: int | None = None, categories: str | None = None, sort: str | None = None):
    settings = get_settings()
    if days_override is not None:
        settings.arxiv_ingest_days = days_override
    if categories is not None:
        settings.arxiv_categories = categories
    if sort is not None:
        settings.arxiv_sort_by = sort
    ts = datetime.now().isoformat(timespec="seconds")
    print(f"[schedule_ingest] {ts} starting ingest for last {settings.arxiv_ingest_days} day(s)...", flush=True)
    try:
        result = ingest_recent_abstracts(settings)
        print(f"[schedule_ingest] completed: {result}", flush=True)
    except Exception as e:
        print(f"[schedule_ingest] ERROR: {e}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Schedule periodic arXiv abstracts ingestion")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--every-hours", type=int, help="Run ingestion every N hours")
    group.add_argument("--every-minutes", type=int, help="Run ingestion every N minutes")
    group.add_argument("--at", type=str, help="Run daily at HH:MM (24h)")
    parser.add_argument("--days", type=int, default=None, help="Override ingestion lookback window (days)")
    parser.add_argument("--categories", type=str, default=None, help="Override arXiv categories for ingestion")
    parser.add_argument("--sort", type=str, choices=["updated", "submitted"], default=None, help="Override sort: updated|submitted")
    parser.add_argument("--run-now", action="store_true", help="Run one ingestion immediately on startup")

    args = parser.parse_args()

    if args.run_now:
        run_ingest(args.days, args.categories, args.sort)

    scheduler = BlockingScheduler()

    if args.every_hours is not None:
        scheduler.add_job(lambda: run_ingest(args.days, args.categories, args.sort), IntervalTrigger(hours=args.every_hours))
        print(f"[schedule_ingest] scheduled every {args.every_hours} hour(s)")
    elif args.every_minutes is not None:
        scheduler.add_job(lambda: run_ingest(args.days, args.categories, args.sort), IntervalTrigger(minutes=args.every_minutes))
        print(f"[schedule_ingest] scheduled every {args.every_minutes} minute(s)")
    else:
        try:
            hh, mm = [int(x) for x in args.at.split(":", 1)]
        except Exception:
            print("--at must be in HH:MM 24h format", file=sys.stderr)
            sys.exit(2)
        scheduler.add_job(lambda: run_ingest(args.days, args.categories, args.sort), CronTrigger(hour=hh, minute=mm))
        print(f"[schedule_ingest] scheduled daily at {hh:02d}:{mm:02d}")

    def handle_sig(signum, frame):
        print("[schedule_ingest] stopping scheduler...")
        scheduler.shutdown(wait=False)
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    print("[schedule_ingest] running. Press Ctrl+C to exit.")
    scheduler.start()


if __name__ == "__main__":
    main()
