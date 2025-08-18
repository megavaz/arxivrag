from __future__ import annotations

import argparse
import json

from application.settings import get_settings
from application.ingest_abstracts import ingest_recent_abstracts


def main():
    parser = argparse.ArgumentParser(description="Ingest recent arXiv CS abstracts into Weaviate")
    parser.add_argument("--days", type=int, default=None, help="Number of days to look back (overrides settings)")
    parser.add_argument("--categories", type=str, default=None, help="arXiv categories query, e.g. 'cs.*' or 'cs.AI+cs.LG'")
    parser.add_argument("--sort", type=str, choices=["updated", "submitted"], default=None, help="Sort/filter by last updated or submitted date")
    args = parser.parse_args()

    settings = get_settings()
    if args.days is not None:
        settings.arxiv_ingest_days = args.days
    if args.categories is not None:
        settings.arxiv_categories = args.categories
    if args.sort is not None:
        settings.arxiv_sort_by = args.sort

    result = ingest_recent_abstracts(settings)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
