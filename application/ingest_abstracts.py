from __future__ import annotations

from typing import Dict, List
from uuid import NAMESPACE_URL, uuid5

from langchain_weaviate.vectorstores import WeaviateVectorStore
import logging
from weaviate.classes.query import Filter

from application.settings import Settings
from application.weaviate_client import get_client
from application.weaviate_schema import ensure_collections, ABSTRACT_COLLECTION
from application.embeddings import get_embedding_model
from application.arxiv_api import iter_cs_recent


def _make_uuid(arxiv_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"arxiv:{arxiv_id}"))


def ingest_recent_abstracts(settings: Settings) -> Dict:
    logger = logging.getLogger(__name__)
    client = get_client(settings)
    try:
        ensure_collections(client)

        embedding = get_embedding_model(settings.openai_api_key)
        vectorstore = WeaviateVectorStore(
            client=client,
            index_name=ABSTRACT_COLLECTION,
            text_key="abstract",
            embedding=embedding,
        )

        # Weaviate collection handle for existence checks
        abstracts = client.collections.get(ABSTRACT_COLLECTION)

        inserted = 0
        skipped = 0

        pending: List[Dict] = []

        def flush_pending() -> None:
            nonlocal inserted, skipped, pending
            if not pending:
                return
            # Build OR filter to check existence of any arxiv_id in this batch
            filters = Filter.any_of(
                [Filter.by_property("arxiv_id").equal(r["arxiv_id"]) for r in pending]
            )
            try:
                exists = abstracts.query.fetch_objects(
                    limit=len(pending),
                    filters=filters,
                    return_properties=["arxiv_id"],
                )
                existing_ids = set(
                    [
                        obj.properties.get("arxiv_id")
                        for obj in getattr(exists, "objects", [])
                        if getattr(obj, "properties", None) is not None
                        and isinstance(obj.properties, dict)
                        and obj.properties.get("arxiv_id") is not None
                    ]
                )
            except Exception:
                logger.exception("Failed existence check for batch; proceeding without skip optimization")
                existing_ids = set()

            batch_texts: List[str] = []
            batch_metas: List[Dict] = []
            batch_ids: List[str] = []

            for rec in pending:
                if rec["arxiv_id"] in existing_ids:
                    skipped += 1
                    continue
                text = f"{rec['title'].strip()}\n\n{rec['abstract'].strip()}"
                meta = {
                    "arxiv_id": rec["arxiv_id"],
                    "title": rec["title"],
                    "authors": rec["authors"],
                    "primary_cat": rec["primary_cat"],
                    "version": rec["version"],
                    "pdf_url": rec["pdf_url"],
                    "html_url": rec["html_url"],
                    "fulltext_ready": False,
                }
                batch_texts.append(text)
                batch_metas.append(meta)
                batch_ids.append(_make_uuid(rec["arxiv_id"]))

            if batch_texts:
                try:
                    vectorstore.add_texts(texts=batch_texts, metadatas=batch_metas, ids=batch_ids)
                    inserted += len(batch_texts)
                except Exception:
                    logger.exception("Failed adding batch of %d abstracts", len(batch_texts))

            pending = []

        for rec in iter_cs_recent(
            days=settings.arxiv_ingest_days,
            page_size=settings.arxiv_page_size,
            delay_seconds=settings.arxiv_request_delay,
            daily_cap=settings.arxiv_daily_cap,
            categories=settings.arxiv_categories,
            sort_by=settings.arxiv_sort_by,
            user_agent=settings.arxiv_user_agent,
        ):
            pending.append(rec)
            if len(pending) >= 64:
                flush_pending()

        # flush remaining
        flush_pending()

        return {"inserted": inserted, "skipped": skipped}
    finally:
        try:
            client.close()
        except Exception:
            logger.exception("Failed to close Weaviate client in ingest")
