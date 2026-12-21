import hashlib
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import HTTPException

from infrastructure.cache.redis_client import (
    get_redis_client
)


from core.config import get_settings

settings = get_settings()

REQUEST_LIMIT = settings.guest_request_limit
WINDOW_SECONDS = settings.rate_limit_window_seconds
SESSION_TIMEOUT = settings.session_inactivity_seconds
DOCUMENT_LIMIT = settings.guest_document_limit

EXPIRATION_KEY = "arags:sessions:expiration"


# ==================================================
# ATOMIC REQUEST ADMISSION
# ==================================================

ADMISSION_SCRIPT = """
local session = redis.call('GET', KEYS[1])

if not session then
    return {-1, 0}
end

if redis.call('GET', KEYS[2]) ~= ARGV[1] then
    return {-1, 0}
end

local data = cjson.decode(session)

if data.status ~= 'active' then
    return {-1, 0}
end

local clock = redis.call('TIME')
local now = tonumber(clock[1]) +
            tonumber(clock[2]) / 1000000

local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local timeout = tonumber(ARGV[4])
local incoming = tonumber(ARGV[5])
local document_limit = tonumber(ARGV[6])

-- Prevent simultaneous requests.

if redis.call('EXISTS', KEYS[4]) == 1 then
    return {-2, 0}
end

-- Enforce the session document limit.

local document_count =
    tonumber(data.document_count or 0)

if document_count + incoming > document_limit then
    return {-3, 0}
end

-- Remove requests outside the sliding window.

redis.call(
    'ZREMRANGEBYSCORE',
    KEYS[3],
    '-inf',
    now - window
)

local count = redis.call('ZCARD', KEYS[3])

if count >= limit then

    local oldest = redis.call(
        'ZRANGE', KEYS[3], 0, 0, 'WITHSCORES'
    )

    local retry_after = math.max(
        1,
        math.ceil(
            tonumber(oldest[2]) + window - now
        )
    )

    return {-4, retry_after}
end

-- Record the accepted request.

redis.call('ZADD', KEYS[3], now, ARGV[7])
redis.call('EXPIRE', KEYS[3], window)

-- Reserve the document capacity.

data.document_count = document_count + incoming
data.request_count =
    tonumber(data.request_count or 0) + 1

data.last_activity = ARGV[8]
data.expires_at = ARGV[9]

-- Store the token key for later cleanup.

data.token_key = KEYS[2]

-- Refresh session expiration.

redis.call(
    'SET', KEYS[1],
    cjson.encode(data),
    'EX', timeout
)

redis.call('EXPIRE', KEYS[2], timeout)

redis.call(
    'ZADD',
    KEYS[5],
    now + timeout,
    ARGV[1]
)

if redis.call('EXISTS', KEYS[6]) == 1 then
    redis.call('EXPIRE', KEYS[6], timeout)
end

-- Protect the session while processing.

redis.call('SET', KEYS[4], ARGV[7])

return {1, limit - count - 1}
"""


# ==================================================
# ADMIT REQUEST
# ==================================================

def admit_request(
    user_id: str,
    session_token: str,
    incoming_documents: int = 0
) -> dict:

    redis_client = get_redis_client()

    request_id = str(uuid4())

    token_hash = hashlib.sha256(
        session_token.encode("utf-8")
    ).hexdigest()

    now = datetime.now(timezone.utc)

    expires_at = datetime.fromtimestamp(
        now.timestamp() + SESSION_TIMEOUT,
        tz=timezone.utc
    )

    result = redis_client.eval(
        ADMISSION_SCRIPT,
        6,

        f"arags:session:{user_id}",
        f"arags:token:{token_hash}",
        f"arags:rate_limit:{user_id}",
        f"arags:processing:{user_id}",
        EXPIRATION_KEY,
        f"arags:conversation:{user_id}",

        user_id,
        WINDOW_SECONDS,
        REQUEST_LIMIT,
        SESSION_TIMEOUT,
        incoming_documents,
        DOCUMENT_LIMIT,
        request_id,
        now.isoformat(),
        expires_at.isoformat()
    )

    status = int(result[0])

    if status == -1:

        raise HTTPException(
            status_code=401,
            detail="Your guest session has expired."
        )

    if status == -2:

        raise HTTPException(
            status_code=409,
            detail=(
                "Another request is being processed. "
                "Please wait."
            )
        )

    if status == -3:

        raise HTTPException(
            status_code=400,
            detail=(
                "You can upload a maximum of "
                "2 documents per guest session."
            )
        )

    if status == -4:

        retry_after = int(result[1])

        raise HTTPException(
            status_code=429,
            detail=(
                f"Request limit reached. You can make "
                f"{REQUEST_LIMIT} requests per "
                f"{settings.rate_limit_window_minutes} minutes."
            ),
            headers={
                "Retry-After": str(retry_after)
            }
        )

    if status != 1:

        raise RuntimeError(
            "Unexpected request admission result."
        )

    return {
        "request_id": request_id,
        "remaining_requests": int(result[1]),
        "expires_at": expires_at.isoformat()
    }


# ==================================================
# RELEASE REQUEST LOCK
# ==================================================

RELEASE_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then

    redis.call('DEL', KEYS[1])

    return 1
end

return 0
"""


def release_request(
    user_id: str,
    request_id: str
) -> None:

    redis_client = get_redis_client()

    redis_client.eval(
        RELEASE_SCRIPT,
        1,
        f"arags:processing:{user_id}",
        request_id
    )