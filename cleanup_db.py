from __future__ import annotations

import argparse
import sys
from typing import Dict, List
from uuid import NAMESPACE_URL, uuid5
import logging

from weaviate.classes.query import Filter

from application.settings import get_settings
from application.weaviate_client import get_client
from application.weaviate_schema import ensure_collections, ABSTRACT_COLLECTION, SECTION_COLLECTION


def _abs_uuid(arxiv_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"arxiv:{arxiv_id}"))


def cleanup_sections_only() -> Dict:
    """Delete all Section objects and set Abstract.fulltext_ready = False.

    Drops the Section collection (fastest way to purge), recreates it,
    then scans Abstract objects with fulltext_ready=True and flips them to False.
    """
    logging.basicConfig(level=logging.ERROR, format="[%(levelname)s] %(message)s")
    logger = logging.getLogger("cleanup")
    settings = get_settings()
    client = get_client(settings)
    try:
        cols = client.collections
        existing = set(cols.list_all())

        # Count sections before
        before_sections = 0
        if SECTION_COLLECTION in existing:
            try:
                before_sections = cols.get(SECTION_COLLECTION).aggregate.over_all(total_count=True).total_count or 0
            except Exception:
                before_sections = 0

        # Drop Section collection if present
        if SECTION_COLLECTION in existing:
            cols.delete(SECTION_COLLECTION)

        # Ensure collections (recreate Section; keep Abstract as-is)
        ensure_collections(client)

        # Count sections after (should be zero)
        after_sections = 0
        try:
            after_sections = cols.get(SECTION_COLLECTION).aggregate.over_all(total_count=True).total_count or 0
        except Exception:
            after_sections = 0

        # Flip fulltext_ready to False for all abstracts (sections were purged)
        abstracts = cols.get(ABSTRACT_COLLECTION)
        flipped = 0
        try:
            # Paginate through all abstracts to avoid server-side caps (e.g., 10k)
            cursor = None
            while True:
                res = abstracts.query.fetch_objects(
                    limit=1000,
                    after=cursor,
                    return_properties=["arxiv_id", "fulltext_ready"],
                )
                objs = getattr(res, "objects", []) or []
                for obj in objs:
                    try:
                        uid = getattr(obj, "uuid", None)
                        if not uid:
                            continue
                        abstracts.data.update(uuid=uid, properties={"fulltext_ready": False})
                        flipped += 1
                    except Exception:
                        logger.exception("Failed resetting fulltext_ready for an abstract")
                page = getattr(res, "page_info", None)
                if not getattr(page, "has_next_page", False):
                    break
                cursor = getattr(page, "end_cursor", None)
        except Exception:
            logger.exception("Failed fetching abstracts for reset; proceeding anyway")

        return {
            "sections_purged": True,
            "sections_count_before": before_sections,
            "sections_count_after": after_sections,
            "abstracts_flag_reset": flipped,
        }
    finally:
        try:
            client.close()
        except Exception:
            logger.exception("Failed to close Weaviate client")


def cleanup_all() -> Dict:
    """Completely clear both collections and recreate empty schema."""
    settings = get_settings()
    client = get_client(settings)
    try:
        cols = client.collections
        existing = set(cols.list_all())

        # Count before
        before_sections = 0
        before_abstracts = 0
        if SECTION_COLLECTION in existing:
            try:
                before_sections = cols.get(SECTION_COLLECTION).aggregate.over_all(total_count=True).total_count or 0
            except Exception:
                before_sections = 0
        if ABSTRACT_COLLECTION in existing:
            try:
                before_abstracts = cols.get(ABSTRACT_COLLECTION).aggregate.over_all(total_count=True).total_count or 0
            except Exception:
                before_abstracts = 0
        if SECTION_COLLECTION in existing:
            cols.delete(SECTION_COLLECTION)
        if ABSTRACT_COLLECTION in existing:
            cols.delete(ABSTRACT_COLLECTION)

        # Recreate from our canonical schema
        ensure_collections(client)
        # Count after (should be zeros)
        after_sections = 0
        after_abstracts = 0
        try:
            after_sections = cols.get(SECTION_COLLECTION).aggregate.over_all(total_count=True).total_count or 0
        except Exception:
            after_sections = 0
        try:
            after_abstracts = cols.get(ABSTRACT_COLLECTION).aggregate.over_all(total_count=True).total_count or 0
        except Exception:
            after_abstracts = 0

        return {
            "db_cleared": True,
            "sections_count_before": before_sections,
            "abstracts_count_before": before_abstracts,
            "sections_count_after": after_sections,
            "abstracts_count_after": after_abstracts,
        }
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Cleanup utility for arxivrag. Either purge section cache and reset flags, or clear all data."
        )
    )
    parser.add_argument(
        "--mode",
        choices=["sections", "all"],
        default="sections",
        help="'sections' deletes Section objects and resets Abstract.fulltext_ready; 'all' clears both collections.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation prompt (dangerous for --mode all)",
    )
    args = parser.parse_args()

    if args.mode == "all" and not args.yes:
        resp = input("This will delete ALL data (Abstract + Section). Type 'yes' to continue: ").strip().lower()
        if resp != "yes":
            print("Aborted.")
            sys.exit(1)

    if args.mode == "sections":
        result = cleanup_sections_only()
    else:
        result = cleanup_all()

    print(result)


if __name__ == "__main__":
    main()
