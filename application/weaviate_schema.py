from __future__ import annotations

from weaviate.classes.config import Property, DataType, Configure


ABSTRACT_COLLECTION = "Abstract"
SECTION_COLLECTION = "Section"


def ensure_collections(client) -> None:
    """Ensure Abstract and Section collections exist with external vectors.

    - Abstract: persistent metadata and vector of title + abstract
    - Section: ephemeral passages with last_access_ts used for cache eviction
    """
    collections = client.collections

    if ABSTRACT_COLLECTION not in collections.list_all():
        collections.create(
            name=ABSTRACT_COLLECTION,
            # Use deprecated vectorizer_config for compatibility with the installed client version.
            vectorizer_config=Configure.Vectorizer.none(),
            properties=[
                Property(name="arxiv_id", data_type=DataType.TEXT),
                Property(name="title", data_type=DataType.TEXT),
                Property(name="abstract", data_type=DataType.TEXT),
                Property(name="authors", data_type=DataType.TEXT),
                Property(name="primary_cat", data_type=DataType.TEXT),
                Property(name="version", data_type=DataType.TEXT),
                Property(name="pdf_url", data_type=DataType.TEXT),
                Property(name="html_url", data_type=DataType.TEXT),
                Property(name="fulltext_ready", data_type=DataType.BOOL),
            ],
        )

    if SECTION_COLLECTION not in collections.list_all():
        collections.create(
            name=SECTION_COLLECTION,
            # Use deprecated vectorizer_config for compatibility with the installed client version.
            vectorizer_config=Configure.Vectorizer.none(),
            properties=[
                Property(name="arxiv_id", data_type=DataType.TEXT),
                Property(name="section_path", data_type=DataType.TEXT),
                Property(name="html_anchor", data_type=DataType.TEXT),
                Property(name="text", data_type=DataType.TEXT),
                Property(name="version", data_type=DataType.TEXT),
                Property(name="last_access_ts", data_type=DataType.NUMBER),
            ],
        )
