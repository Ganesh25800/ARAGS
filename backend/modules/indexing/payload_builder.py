from copy import deepcopy

from core.config import get_settings

from modules.indexing.sparse_embedding_service import (
    SPARSE_EMBEDDING_VERSION,
)


def build_payload(
    chunk: dict,
    document_identity: dict,
) -> dict:

    settings = get_settings()

    metadata = deepcopy(
        chunk["metadata"]
    )

    return {

        # Ownership information

        "user_type": document_identity["user_type"],

        "user_id": document_identity["user_id"],

        "session_id": document_identity["session_id"],

        "owner_id": document_identity["owner_id"],


        # Document information

        "document_id": document_identity["document_id"],

        "indexing_id": document_identity["indexing_id"],

        "document_version": (
            document_identity["document_version"]
        ),

        "document_name": (
            document_identity["document_name"]
        ),

        "document_checksum": (
            document_identity["document_checksum"]
        ),


        # Chunk information

        "chunk_id": chunk["chunk_id"],

        "chunk_index": chunk["chunk_index"],

        "text": chunk["text"],


        # Lifecycle information

        "created_at": document_identity["created_at"],

        "expires_at": document_identity["expires_at"],

        "status": "staging",


        # Embedding information

        "embedding_model": settings.embedding_model,

        "embedding_dimensions": (
            settings.embedding_dimensions
        ),

        "sparse_embedding_version": (
            SPARSE_EMBEDDING_VERSION
        ),


        # Original ingestion metadata

        "metadata": metadata,
    }


def build_payloads(
    chunks: list[dict],
    document_identity: dict,
) -> list[dict]:

    return [
        build_payload(
            chunk,
            document_identity,
        )
        for chunk in chunks
    ]