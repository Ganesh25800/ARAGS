import asyncio

import structlog

from qdrant_client import models

from infrastructure.cache.redis_client import (
    get_redis_client
)

from infrastructure.vectorstore.qdrant_client import (
    get_qdrant_client
)


logger = structlog.get_logger(__name__)

from core.config import get_settings

settings = get_settings()

CLEANUP_INTERVAL = settings.session_cleanup_interval_seconds

EXPIRATION_KEY = "arags:sessions:expiration"

DOCUMENT_COLLECTION = "documents"

CLEANUP_BATCH_SIZE = 100


# ==================================================
# ATOMIC CLEANUP CLAIM
# ==================================================

CLAIM_SCRIPT = """
local clock = redis.call('TIME')
local now = tonumber(clock[1])

local expires_at = redis.call(
    'ZSCORE', KEYS[1], ARGV[1]
)

if not expires_at then
    return 0
end

if tonumber(expires_at) > now then
    return 0
end

-- Do not delete data while a request is processing.

if redis.call('EXISTS', KEYS[3]) == 1 then
    return 0
end

-- Prevent further authenticated requests.

redis.call('DEL', KEYS[2])

return 1
"""


# ==================================================
# DELETE QDRANT DATA
# ==================================================

def delete_user_vectors(user_id: str) -> None:

    client = get_qdrant_client()

    user_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="user_type",
                match=models.MatchValue(
                    value="guest"
                )
            ),
            models.FieldCondition(
                key="session_id",
                match=models.MatchValue(
                    value=user_id
                )
            )
        ]
    )

    client.delete(
        collection_name=DOCUMENT_COLLECTION,
        points_selector=models.FilterSelector(
            filter=user_filter
        ),
        wait=True
    )

    # Verify that no guest-owned points remain.

    remaining = client.count(
        collection_name=DOCUMENT_COLLECTION,
        count_filter=user_filter,
        exact=True
    ).count

    if remaining != 0:

        raise RuntimeError(
            "Guest vector deletion verification failed."
        )

    logger.info(
        "guest_vectors_deleted",
        user_id=user_id,
        remaining_points=remaining
    )


# ==================================================
# DELETE REDIS DATA
# ==================================================

def delete_user_redis_data(user_id: str) -> None:

    redis_client = get_redis_client()

    # Remove any token mappings belonging to this guest.

    for key in redis_client.scan_iter(
        match="arags:token:*",
        count=100
    ):

        if redis_client.get(key) == user_id:
            redis_client.delete(key)

    keys = [
        f"arags:session:{user_id}",
        f"arags:conversation:{user_id}",
        f"arags:rate_limit:{user_id}",
        f"arags:processing:{user_id}",
        f"arags:pending:{user_id}",
        f"arags:documents:{user_id}"
    ]

    pipeline = redis_client.pipeline(
        transaction=True
    )

    pipeline.delete(*keys)

    # Remove the cleanup schedule only after
    # Qdrant deletion has succeeded.

    pipeline.zrem(
        EXPIRATION_KEY,
        user_id
    )

    pipeline.execute()

    logger.info(
        "guest_redis_data_deleted",
        user_id=user_id
    )


# ==================================================
# CLEANUP SINGLE SESSION
# ==================================================

def cleanup_user(user_id: str) -> bool:

    redis_client = get_redis_client()

    claimed = redis_client.eval(
        CLAIM_SCRIPT,
        3,
        EXPIRATION_KEY,
        f"arags:session:{user_id}",
        f"arags:processing:{user_id}",
        user_id
    )

    if claimed != 1:
        return False

    try:

        logger.info(
            "guest_cleanup_started",
            user_id=user_id
        )

        delete_user_vectors(user_id)

        delete_user_redis_data(user_id)

        logger.info(
            "guest_cleanup_completed",
            user_id=user_id
        )

        return True

    except Exception as error:

        # Keep the expiration entry so that
        # cleanup can be retried.

        logger.error(
            "guest_cleanup_failed",
            user_id=user_id,
            error_type=type(error).__name__
        )

        return False


# ==================================================
# FIND EXPIRED SESSIONS
# ==================================================

def cleanup_expired_sessions() -> dict:

    redis_client = get_redis_client()

    seconds, _ = redis_client.time()

    expired_users = redis_client.zrangebyscore(
        EXPIRATION_KEY,
        "-inf",
        seconds,
        start=0,
        num=CLEANUP_BATCH_SIZE
    )

    cleaned = 0

    for user_id in expired_users:

        if cleanup_user(user_id):
            cleaned += 1

    return {
        "expired_sessions": len(expired_users),
        "cleaned_sessions": cleaned
    }


# ==================================================
# BACKGROUND WORKER
# ==================================================

async def start_session_cleanup_worker() -> None:

    logger.info(
        "session_cleanup_worker_started",
        interval_seconds=CLEANUP_INTERVAL
    )

    while True:

        try:

            result = await asyncio.to_thread(
                cleanup_expired_sessions
            )

            if result["expired_sessions"] > 0:

                logger.info(
                    "session_cleanup_cycle_completed",
                    **result
                )

        except asyncio.CancelledError:

            raise

        except Exception as error:

            logger.error(
                "session_cleanup_cycle_failed",
                error_type=type(error).__name__
            )

        await asyncio.sleep(CLEANUP_INTERVAL)