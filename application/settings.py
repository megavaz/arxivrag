from __future__ import annotations

import os
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # OpenAI
    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    openai_chat_model: str = Field(default="gpt-5-mini", alias="OPENAI_CHAT_MODEL")
    openai_chat_temperature: float = Field(default=0.2, alias="OPENAI_TEMPERATURE")
    openai_chat_max_tokens: int = Field(default=20000, alias="OPENAI_MAX_TOKENS")
    openai_max_concurrency: int = Field(default=5, alias="OPENAI_MAX_CONCURRENCY")
    openai_embed_batch_size: int = Field(default=64, alias="OPENAI_EMBED_BATCH_SIZE")

    # Weaviate
    weaviate_url: str = Field(default="http://localhost:8080", alias="WEAVIATE_URL")
    weaviate_api_key: Optional[str] = Field(default=None, alias="WEAVIATE_API_KEY")

    # Ingestion window and rate limiting
    arxiv_categories: str = Field(default="cs.*", alias="ARXIV_CATEGORIES")
    arxiv_ingest_days: int = Field(default=3, alias="ARXIV_INGEST_DAYS")
    arxiv_request_delay: float = Field(default=3.1, alias="ARXIV_REQUEST_DELAY")
    arxiv_daily_cap: int = Field(default=2500, alias="ARXIV_DAILY_CAP")
    arxiv_page_size: int = Field(default=100, alias="ARXIV_MAX_RESULTS_PER_PAGE")
    arxiv_sort_by: str = Field(default="updated", alias="ARXIV_SORT_BY")  # 'updated' or 'submitted'
    arxiv_user_agent: str = Field(
        default="arxivrag/0.1 (+https://example.com; contact: N/A)", alias="ARXIV_USER_AGENT"
    )

    # Server settings (for running server.py directly)
    server_host: str = Field(default="127.0.0.1", alias="SERVER_HOST")
    server_port: int = Field(default=8000, alias="SERVER_PORT")


def get_settings() -> Settings:
    return Settings()
