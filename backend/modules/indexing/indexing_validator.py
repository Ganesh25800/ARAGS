import json

from uuid import UUID

import structlog


logger = structlog.get_logger(__name__)


class IndexingValidationError(ValueError):
    """Raised when indexing input validation fails."""


def validate_ownership(
    user_type: str,
    user_id: str | None = None,
    session_id: str | None = None,
) -> None:

    if user_type not in ("registered", "guest"):
        raise IndexingValidationError(
            "Unsupported user type."
        )

    if user_type == "registered":

        if not isinstance(user_id, str) or not user_id.strip():
            raise IndexingValidationError(
                "Registered users require a user ID."
            )

        if user_id != user_id.strip():
            raise IndexingValidationError(
                "User ID contains surrounding whitespace."
            )

    if user_type == "guest":

        if not isinstance(session_id, str) or not session_id.strip():
            raise IndexingValidationError(
                "Guest users require a session ID."
            )

        if session_id != session_id.strip():
            raise IndexingValidationError(
                "Session ID contains surrounding whitespace."
            )

        if user_id is not None:
            raise IndexingValidationError(
                "Guest users cannot have a registered user ID."
            )


def validate_ingestion_output(
    chunked_data: dict,
) -> None:

    if not isinstance(chunked_data, dict):
        raise IndexingValidationError(
            "Ingestion output must be a dictionary."
        )

    required_fields = {
        "document_metadata": dict,
        "document_structure": dict,
        "chunks": list,
        "processing_summary": dict,
    }

    for field, expected_type in required_fields.items():

        if field not in chunked_data:
            raise IndexingValidationError(
                f"Missing required field: {field}"
            )

        if not isinstance(
            chunked_data[field],
            expected_type,
        ):
            raise IndexingValidationError(
                f"Invalid data type: {field}"
            )

    if not chunked_data["chunks"]:
        raise IndexingValidationError(
            "No chunks available for indexing."
        )

    try:

        json.dumps(
            chunked_data,
            allow_nan=False,
        )

    except (TypeError, ValueError) as error:

        raise IndexingValidationError(
            "Ingestion output is not JSON compatible."
        ) from error


def validate_document_metadata(
    metadata: dict,
) -> None:

    file_name = metadata.get("file_name")

    if not isinstance(file_name, str) or not file_name.strip():
        raise IndexingValidationError(
            "Document filename is missing."
        )

    checksum = metadata.get("checksum_sha256")

    if (
        not isinstance(checksum, str)
        or len(checksum) != 64
        or any(
            character not in "0123456789abcdefABCDEF"
            for character in checksum
        )
    ):
        raise IndexingValidationError(
            "Invalid document SHA-256 checksum."
        )


def validate_processing_summary(
    summary: dict,
) -> None:

    if summary.get("processing_status") != "completed":
        raise IndexingValidationError(
            "Document ingestion has not completed."
        )

    chunking_summary = summary.get("chunking")

    if not isinstance(chunking_summary, dict):
        raise IndexingValidationError(
            "Chunking summary is missing."
        )

    validation = chunking_summary.get("validation")

    if not isinstance(validation, dict):
        raise IndexingValidationError(
            "Chunk validation summary is missing."
        )

    if validation.get("is_valid") is not True:
        raise IndexingValidationError(
            "Ingestion validation failed."
        )

    required_zero_fields = (
        "total_errors",
        "missing_source_units",
        "unexpected_source_units",
    )

    for field in required_zero_fields:

        if validation.get(field) != 0:
            raise IndexingValidationError(
                f"Invalid ingestion validation field: {field}"
            )

    coverage = validation.get("document_coverage")

    if (
        not isinstance(coverage, dict)
        or coverage.get("coverage_percentage") != 100.0
    ):
        raise IndexingValidationError(
            "Retained document coverage is incomplete."
        )


def validate_chunk(
    chunk: dict,
    position: int,
) -> str:

    if not isinstance(chunk, dict):
        raise IndexingValidationError(
            f"Chunk {position} must be a dictionary."
        )

    chunk_id = chunk.get("chunk_id")

    if not isinstance(chunk_id, str):
        raise IndexingValidationError(
            f"Chunk {position} has an invalid ID."
        )

    try:

        normalized_chunk_id = str(UUID(chunk_id))

    except ValueError as error:

        raise IndexingValidationError(
            f"Chunk {position} has an invalid UUID."
        ) from error

    chunk_index = chunk.get("chunk_index")

    if type(chunk_index) is not int or chunk_index != position:
        raise IndexingValidationError(
            f"Chunk {position} has an invalid index."
        )

    text = chunk.get("text")

    if not isinstance(text, str) or not text.strip():
        raise IndexingValidationError(
            f"Chunk {position} contains empty text."
        )

    metadata = chunk.get("metadata")

    if not isinstance(metadata, dict):
        raise IndexingValidationError(
            f"Chunk {position} has invalid metadata."
        )

    source_references = metadata.get("source_references")

    if (
        not isinstance(source_references, list)
        or not source_references
        or not all(
            isinstance(reference, dict)
            for reference in source_references
        )
    ):
        raise IndexingValidationError(
            f"Chunk {position} has invalid source references."
        )

    forbidden_fields = {
        "embedding",
        "embeddings",
        "vector",
        "vectors",
    }

    if forbidden_fields.intersection(chunk):
        raise IndexingValidationError(
            f"Chunk {position} already contains vectors."
        )

    if forbidden_fields.intersection(metadata):
        raise IndexingValidationError(
            f"Chunk {position} metadata contains vectors."
        )

    return normalized_chunk_id


def validate_chunks(
    chunks: list,
) -> None:

    seen_chunk_ids = set()

    for position, chunk in enumerate(chunks):

        chunk_id = validate_chunk(
            chunk,
            position,
        )

        if chunk_id in seen_chunk_ids:
            raise IndexingValidationError(
                f"Duplicate chunk ID at position {position}."
            )

        seen_chunk_ids.add(chunk_id)


def validate_indexing_input(
    chunked_data: dict,
    user_type: str,
    user_id: str | None = None,
    session_id: str | None = None,
) -> dict:

    logger.info(
        "indexing_validation_started",
        user_type=user_type,
    )

    validate_ownership(
        user_type=user_type,
        user_id=user_id,
        session_id=session_id,
    )

    validate_ingestion_output(chunked_data)

    validate_document_metadata(
        chunked_data["document_metadata"]
    )

    validate_processing_summary(
        chunked_data["processing_summary"]
    )

    validate_chunks(
        chunked_data["chunks"]
    )

    result = {
        "is_valid": True,
        "user_type": user_type,
        "total_chunks": len(chunked_data["chunks"]),
        "validation_errors": 0,
        "quality_status": (
            chunked_data["processing_summary"].get(
                "quality_status",
                "unverified",
            )
        ),
    }

    logger.info(
        "indexing_validation_completed",
        total_chunks=result["total_chunks"],
        validation_errors=0,
    )

    return result