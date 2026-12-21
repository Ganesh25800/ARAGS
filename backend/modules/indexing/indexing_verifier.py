import math

import structlog

from qdrant_client import QdrantClient, models

from modules.indexing.vector_indexer import (
    COLLECTION_NAME,
    build_document_filter,
)


logger = structlog.get_logger(__name__)


VERIFICATION_BATCH_SIZE = 64


class IndexingVerificationError(RuntimeError):
    """Raised when stored Qdrant points are invalid."""


def verify_point(
    stored_point,
    expected_point: models.PointStruct,
    expected_status: str,
    expected_dimensions: int,
) -> None:

    if str(stored_point.id) != str(expected_point.id):

        raise IndexingVerificationError(
            "Stored point ID does not match."
        )

    payload = stored_point.payload

    if not isinstance(payload, dict):

        raise IndexingVerificationError(
            "Stored point payload is missing."
        )

    expected_payload = dict(
        expected_point.payload
    )

    expected_payload["status"] = expected_status

    if payload != expected_payload:

        raise IndexingVerificationError(
            "Stored point payload does not match expected payload."
        )

    vectors = stored_point.vector

    if not isinstance(vectors, dict):

        raise IndexingVerificationError(
            "Stored point does not contain named vectors."
        )

    dense_vector = vectors.get("dense")

    sparse_vector = vectors.get("sparse")

    if (
        dense_vector is None
        or len(dense_vector) != expected_dimensions
    ):

        raise IndexingVerificationError(
            "Stored dense vector has invalid dimensions."
        )

    if not all(
        math.isfinite(value)
        for value in dense_vector
    ):

        raise IndexingVerificationError(
            "Stored dense vector contains invalid values."
        )

    expected_dense = expected_point.vector["dense"]

    stored_norm = math.sqrt(
        sum(value ** 2 for value in dense_vector)
    )

    expected_norm = math.sqrt(
        sum(value ** 2 for value in expected_dense)
    )

    if stored_norm <= 0 or expected_norm <= 0:

        raise IndexingVerificationError(
            "Stored or expected dense vector has zero norm."
        )

    cosine_similarity = sum(
        left * right
        for left, right in zip(
            dense_vector,
            expected_dense,
            strict=True,
        )
    ) / (stored_norm * expected_norm)

    if cosine_similarity < 0.9999:

        raise IndexingVerificationError(
            "Stored dense vector does not match expected vector."
        )

    if not isinstance(
        sparse_vector,
        models.SparseVector,
    ):

        raise IndexingVerificationError(
            "Stored sparse vector is missing or invalid."
        )

    expected_sparse = expected_point.vector["sparse"]

    if sparse_vector.indices != expected_sparse.indices:

        raise IndexingVerificationError(
            "Stored sparse vector indices do not match."
        )

    if len(sparse_vector.values) != len(expected_sparse.values):

        raise IndexingVerificationError(
            "Stored sparse vector length does not match."
        )

    for actual, expected in zip(
        sparse_vector.values,
        expected_sparse.values,
        strict=True,
    ):

        if not math.isclose(
            actual,
            expected,
            rel_tol=1e-5,
            abs_tol=1e-7,
        ):

            raise IndexingVerificationError(
                "Stored sparse vector weights do not match."
            )


def verify_document_indexing(
    client: QdrantClient,
    points: list[models.PointStruct],
    document_identity: dict,
    expected_dimensions: int,
    collection_name: str = COLLECTION_NAME,
    expected_status: str = "staging",
) -> dict:

    expected_count = len(points)

    document_filter = build_document_filter(
        document_identity,
        status=expected_status,
    )

    count_result = client.count(
        collection_name=collection_name,
        count_filter=document_filter,
        exact=True,
    )

    if count_result.count != expected_count:

        raise IndexingVerificationError(
            f"Expected {expected_count} points, "
            f"but found {count_result.count}."
        )

    verified_points = 0

    for start in range(
        0,
        expected_count,
        VERIFICATION_BATCH_SIZE,
    ):

        batch = points[
            start:start + VERIFICATION_BATCH_SIZE
        ]

        expected_points = {
            str(point.id): point
            for point in batch
        }

        stored_points = client.retrieve(
            collection_name=collection_name,
            ids=[
                point.id
                for point in batch
            ],
            with_payload=True,
            with_vectors=True,
        )

        actual_ids = {
            str(point.id)
            for point in stored_points
        }

        if actual_ids != set(expected_points):

            raise IndexingVerificationError(
                "Stored point IDs do not match expected IDs."
            )

        for stored_point in stored_points:

            expected_point = expected_points[
                str(stored_point.id)
            ]

            verify_point(
                stored_point=stored_point,
                expected_point=expected_point,
                expected_status=expected_status,
                expected_dimensions=expected_dimensions,
            )

            verified_points += 1

    result = {
        "is_valid": True,
        "expected_points": expected_count,
        "stored_points": count_result.count,
        "verified_points": verified_points,
        "missing_points": 0,
        "verification_errors": 0,
        "point_status": expected_status,
    }

    logger.info(
        "qdrant_indexing_verification_completed",
        **result,
    )

    return result


def verify_document_activation(
    client: QdrantClient,
    document_identity: dict,
    expected_count: int,
    collection_name: str = COLLECTION_NAME,
) -> dict:

    active_filter = build_document_filter(
        document_identity,
        status="active",
    )

    staging_filter = build_document_filter(
        document_identity,
        status="staging",
    )

    active_count = client.count(
        collection_name=collection_name,
        count_filter=active_filter,
        exact=True,
    ).count

    staging_count = client.count(
        collection_name=collection_name,
        count_filter=staging_filter,
        exact=True,
    ).count

    if active_count != expected_count:

        raise IndexingVerificationError(
            "Not all document points were activated."
        )

    if staging_count != 0:

        raise IndexingVerificationError(
            "Document still contains staging points."
        )

    return {
        "is_active": True,
        "active_points": active_count,
        "staging_points": staging_count,
    }