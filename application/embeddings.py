from __future__ import annotations

from langchain_openai import OpenAIEmbeddings


def get_embedding_model(api_key: str | None = None) -> OpenAIEmbeddings:
    # Use defaults of the LangChain wrapper; it manages batching internally.
    return OpenAIEmbeddings(model="text-embedding-3-large", api_key=api_key)
