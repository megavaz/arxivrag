from __future__ import annotations

from langchain_openai import OpenAIEmbeddings


def get_embedding_model(api_key: str | None = None) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model="text-embedding-3-large", api_key=api_key)

