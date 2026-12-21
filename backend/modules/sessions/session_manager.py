import json
import secrets
import hashlib

from uuid import uuid4
from datetime import datetime, timezone, timedelta

from core.config import get_settings
from infrastructure.cache.redis_client import get_redis_client


settings = get_settings()


def create_guest_session() -> dict:

    client = get_redis_client()

    user_id = str(uuid4())

    session_token = secrets.token_urlsafe(32)

    token_hash = hashlib.sha256(
        session_token.encode()
    ).hexdigest()

    current_time = datetime.now(timezone.utc)

    expires_at = current_time + timedelta(
        seconds=settings.session_inactivity_seconds
    )

    session_data = {
        "user_id": user_id,
        "status": "active",
        "created_at": current_time.isoformat(),
        "last_activity": current_time.isoformat(),
        "expires_at": expires_at.isoformat(),
        "document_count": 0,
        "request_count": 0
    }

    pipeline = client.pipeline(transaction=True)

    pipeline.set(
        f"arags:session:{user_id}",
        json.dumps(session_data),
        ex=settings.session_inactivity_seconds
    )

    pipeline.set(
        f"arags:token:{token_hash}",
        user_id,
        ex=settings.session_inactivity_seconds
    )

    pipeline.zadd(
        "arags:sessions:expiration",
        {user_id: expires_at.timestamp()}
    )

    pipeline.execute()

    return {
        "session": session_data,
        "session_token": session_token
    }