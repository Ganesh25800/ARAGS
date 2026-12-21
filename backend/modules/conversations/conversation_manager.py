import json
from uuid import uuid4
from datetime import datetime, timezone

import structlog

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
)

from infrastructure.cache.redis_client import (
    get_redis_client,
)


logger = structlog.get_logger(__name__)


CONVERSATION_WINDOW_SIZE = 10

CONVERSATION_KEY_PREFIX = "arags:conversation:"

SESSION_KEY_PREFIX = "arags:session:"


# ==================================================
# 1. GENERATE CONVERSATION KEY
# ==================================================

def get_conversation_key(user_id: str) -> str:

    if not isinstance(user_id, str) or not user_id.strip():

        raise ValueError("A valid user ID is required")

    return f"{CONVERSATION_KEY_PREFIX}{user_id}"


# ==================================================
# 2. STORE CONVERSATION EXCHANGE
# ==================================================

def save_conversation_exchange(
    user_id: str,
    query: str,
    generation_result: dict,
) -> dict:

    redis_client = get_redis_client()

    conversation_key = get_conversation_key(user_id)

    session_key = f"{SESSION_KEY_PREFIX}{user_id}"

    response = generation_result["response"]

    status = generation_result["status"]

    if status not in {
        "completed",
        "pending",
        "denied",
    }:

        raise ValueError("Invalid generation status")

    exchange = {
        "exchange_id": str(uuid4()),

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "user": {
            "content": query
        },

        "assistant": {
            "content": response,
            "status": status,
            "overview": generation_result.get(
                "overview", ""
            )
        }
    }

    serialized_exchange = json.dumps(
        exchange,
        ensure_ascii=False
    )

    # Atomically check session expiration,
    # append the exchange and synchronize its TTL.

    script = """
        local ttl = redis.call('PTTL', KEYS[1])

        if ttl <= 0 then
            return -1
        end

        local count = redis.call(
            'RPUSH',
            KEYS[2],
            ARGV[1]
        )

        redis.call(
            'PEXPIRE',
            KEYS[2],
            ttl
        )

        return count
    """

    total_exchanges = redis_client.eval(
        script,
        2,
        session_key,
        conversation_key,
        serialized_exchange
    )

    if total_exchanges == -1:

        raise RuntimeError(
            "Guest session has expired"
        )

    logger.info(
        "conversation_exchange_saved",
        user_id=user_id,
        exchange_id=exchange["exchange_id"],
        total_exchanges=total_exchanges,
        response_status=status
    )

    return {
        "exchange_id": exchange["exchange_id"],
        "total_exchanges": total_exchanges
    }


# ==================================================
# 3. RETRIEVE RECENT CONVERSATION EXCHANGES
# ==================================================

def get_recent_conversations(
    user_id: str,
    limit: int = CONVERSATION_WINDOW_SIZE,
) -> list[dict]:

    if not 1 <= limit <= CONVERSATION_WINDOW_SIZE:

        raise ValueError(
            "Conversation limit must be between 1 and 10"
        )

    redis_client = get_redis_client()

    conversation_key = get_conversation_key(user_id)

    session_key = f"{SESSION_KEY_PREFIX}{user_id}"

    script = """
        if redis.call('PTTL', KEYS[1]) <= 0 then
            return {}
        end

        return redis.call(
            'LRANGE',
            KEYS[2],
            -tonumber(ARGV[1]),
            -1
        )
    """

    stored_exchanges = redis_client.eval(
        script,
        2,
        session_key,
        conversation_key,
        limit
    )

    conversations = [
        json.loads(exchange)
        for exchange in stored_exchanges
    ]

    logger.info(
        "conversation_history_retrieved",
        user_id=user_id,
        retrieved_exchanges=len(conversations),
        window_size=limit
    )

    return conversations


# ==================================================
# 4. BUILD LANGCHAIN CONVERSATION HISTORY
# ==================================================

def build_conversation_history(
    conversations: list[dict],
) -> list:

    history = []

    for exchange in conversations:

        user_message = HumanMessage(
            content=exchange["user"]["content"]
        )

        assistant_message = AIMessage(
            content=exchange["assistant"]["content"]
        )

        history.append(user_message)

        history.append(assistant_message)

    logger.info(
        "conversation_history_built",
        total_messages=len(history)
    )

    return history


# ==================================================
# 5. GET CONVERSATION HISTORY FOR LLM
# ==================================================

def get_conversation_history(
    user_id: str,
) -> list:

    conversations = get_recent_conversations(
        user_id=user_id
    )

    return build_conversation_history(
        conversations
    )


# ==================================================
# 6. COUNT CONVERSATION EXCHANGES
# ==================================================

def get_conversation_count(
    user_id: str,
) -> int:

    redis_client = get_redis_client()

    conversation_key = get_conversation_key(user_id)

    return redis_client.llen(
        conversation_key
    )


# ==================================================
# 7. DELETE CONVERSATION HISTORY
# ==================================================

def delete_conversation_history(
    user_id: str,
) -> bool:

    redis_client = get_redis_client()

    conversation_key = get_conversation_key(user_id)

    deleted = redis_client.delete(
        conversation_key
    )

    logger.info(
        "conversation_history_deleted",
        user_id=user_id,
        deleted=bool(deleted)
    )

    return bool(deleted)