from functools import lru_cache

from qdrant_client import QdrantClient

from core.config import get_settings
import structlog


logger = structlog.get_logger(__name__)


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """
    Create and return a reusable Qdrant client.
    """

    settings = get_settings()

    logger.info(
        "qdrant_client_initialization_started",
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        prefer_grpc=settings.qdrant_prefer_grpc,
    )

    client = QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        grpc_port=settings.qdrant_grpc_port,
        prefer_grpc=settings.qdrant_prefer_grpc,
        timeout=settings.qdrant_timeout_seconds,
    )

    logger.info("qdrant_client_initialized")

    return client


def check_qdrant_connection() -> bool:
    """
    Verify connectivity with the Qdrant server.
    """

    try:
        client = get_qdrant_client()

        collections = client.get_collections()

        logger.info(
            "qdrant_connection_successful",
            collection_count=len(collections.collections),
        )

        return True

    except Exception as exc:
        logger.error(
            "qdrant_connection_failed",
            error_type=type(exc).__name__,
        )

        return False


def close_qdrant_client() -> None:
    """
    Close the cached Qdrant client and release resources.
    """

    if get_qdrant_client.cache_info().currsize == 0:
        return

    client = get_qdrant_client()

    try:
        client.close()
    finally:
        get_qdrant_client.cache_clear()

    logger.info("qdrant_client_closed")