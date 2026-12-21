
from functools import lru_cache

import redis
import structlog

from core.config import get_settings


settings = get_settings()
logger = structlog.get_logger(__name__)


@lru_cache(maxsize=1)
def get_redis_client() -> redis.Redis:

    logger.info("initializing_redis_client")

    client = redis.Redis(
        host=settings.redis_host,
        port=settings.redis_port,
        db=settings.redis_db,
        decode_responses=True,
        max_connections=settings.redis_max_connections,
        socket_timeout=settings.redis_socket_timeout,
        socket_connect_timeout=settings.redis_connect_timeout
    )

    try:

        client.ping()

    except redis.RedisError as error:

        client.close()

        logger.error(
            "redis_connection_failed",
            error=str(error)
        )

        raise

    logger.info("redis_connection_successful")

    return client


def check_redis_connection() -> bool:

    try:

        return bool(get_redis_client().ping())

    except redis.RedisError:

        return False


def close_redis_client() -> None:

    if get_redis_client.cache_info().currsize == 0:

        return

    try:

        get_redis_client().close()

    finally:

        get_redis_client.cache_clear()

        logger.info("redis_connection_closed")
