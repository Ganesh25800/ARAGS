import json

from uuid import uuid4, uuid5, NAMESPACE_URL

from datetime import datetime, timezone, timedelta


def generate_document_id() -> str:

    return str(uuid4())


def generate_indexing_id() -> str:

    return str(uuid4())


def generate_point_id(
    document_id: str,
    chunk_id: str,
    user_type: str,
    owner_id: str,
    indexing_id: str,
) -> str:

    identifier = json.dumps(
        [
            "arags",
            user_type,
            owner_id,
            document_id,
            indexing_id,
            chunk_id,
        ],
        separators=(",", ":"),
        ensure_ascii=False,
    )

    return str(
        uuid5(
            NAMESPACE_URL,
            identifier,
        )
    )


def create_document_identity(
    chunked_data: dict,
    user_type: str,
    user_id: str | None = None,
    session_id: str | None = None,
    session_expires_at: str | None = None,
) -> dict:

    metadata = chunked_data["document_metadata"]

    now = datetime.now(timezone.utc)

    owner_id = (
        user_id
        if user_type == "registered"
        else session_id
    )

    expires_at = None

    if user_type == "guest":

        if session_expires_at is not None:

            expiration = datetime.fromisoformat(
                session_expires_at.replace("Z", "+00:00")
            )

            if expiration.tzinfo is None:
                raise ValueError(
                    "Session expiration must include a timezone."
                )

            if expiration <= now:
                raise ValueError(
                    "Guest session has already expired."
                )

            if expiration > now + timedelta(hours=24):
                raise ValueError(
                    "Guest expiration exceeds maximum lifetime."
                )

            expires_at = expiration.astimezone(
                timezone.utc
            ).isoformat()

        else:

            # Temporary development fallback.
            # Production expiration must come from
            # the authenticated session service.

            expires_at = (
                now + timedelta(hours=24)
            ).isoformat()

    return {
        "document_id": generate_document_id(),
        "indexing_id": generate_indexing_id(),
        "document_version": 1,
        "document_name": metadata["file_name"],
        "document_checksum": metadata["checksum_sha256"],
        "user_type": user_type,
        "user_id": user_id,
        "session_id": (
            session_id
            if user_type == "guest"
            else None
        ),
        "owner_id": owner_id,
        "created_at": now.isoformat(),
        "expires_at": expires_at,
    }