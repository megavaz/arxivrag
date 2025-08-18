from __future__ import annotations

from typing import Optional, Tuple
from urllib.parse import urlparse

import weaviate
from weaviate.auth import AuthApiKey

from application.settings import Settings


def _parse_weaviate_endpoints(url: str) -> Tuple[str, int, bool]:
    parsed = urlparse(url)
    scheme = parsed.scheme or "http"
    secure = scheme == "https"
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if secure else 8080)
    return host, port, secure


def get_client(settings: Settings):
    """Create a Weaviate v4 client from settings.

    Uses connect_to_custom so it works for both local and remote deployments.
    """
    host, port, secure = _parse_weaviate_endpoints(settings.weaviate_url)

    # gRPC usually runs on 50051 by default; if using WCS the same host applies.
    grpc_port = 50051

    auth = AuthApiKey(settings.weaviate_api_key) if settings.weaviate_api_key else None

    client = weaviate.connect_to_custom(
        http_host=host,
        http_port=port,
        http_secure=secure,
        grpc_host=host,
        grpc_port=grpc_port,
        grpc_secure=secure,
        auth_credentials=auth,
    )
    return client
