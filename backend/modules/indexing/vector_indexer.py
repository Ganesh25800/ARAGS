import structlog

from qdrant_client import QdrantClient, models


logger = structlog.get_logger(__name__)


COLLECTION_NAME = "documents"

INDEXING_BATCH_SIZE = 64


class VectorIndexingError(RuntimeError):
    """Raised when Qdrant indexing fails."""


def build_document_filter(
    document_identity: dict,
    status: str | None = None,
) -> models.Filter:

    conditions = [

        models.FieldCondition(
            key="document_id",
            match=models.MatchValue(
                value=document_identity["document_id"]
            ),
        ),

        models.FieldCondition(
            key="indexing_id",
            match=models.MatchValue(
                value=document_identity["indexing_id"]
            ),
        ),

        models.FieldCondition(
            key="user_type",
            match=models.MatchValue(
                value=document_identity["user_type"]
            ),
        ),

    ]

    ownership_field = (
        "user_id"
        if document_identity["user_type"] == "registered"
        else "session_id"
    )

    conditions.append(

        models.FieldCondition(
            key=ownership_field,
            match=models.MatchValue(
                value=document_identity["owner_id"]
            ),
        )

    )

    if status is not None:

        conditions.append(

            models.FieldCondition(
                key="status",
                match=models.MatchValue(
                    value=status
                ),
            )

        )

    return models.Filter(
        must=conditions
    )


def validate_collection(
    client: QdrantClient,
    expected_dimensions: int,
    collection_name: str = COLLECTION_NAME,
) -> None:

    if not client.collection_exists(
        collection_name
    ):

        raise VectorIndexingError(
            f"Collection '{collection_name}' does not exist."
        )

    collection = client.get_collection(
        collection_name=collection_name
    )

    parameters = collection.config.params

    vectors = parameters.vectors

    if not isinstance(vectors, dict):

        raise VectorIndexingError(
            "Collection does not support named dense vectors."
        )

    dense_vector = vectors.get("dense")

    if dense_vector is None:

        raise VectorIndexingError(
            "Collection is missing the dense vector configuration."
        )

    if dense_vector.size != expected_dimensions:

        raise VectorIndexingError(
            "Collection embedding dimensions do not match."
        )

    if dense_vector.distance != models.Distance.COSINE:

        raise VectorIndexingError(
            "Collection must use cosine distance."
        )

    sparse_vectors = parameters.sparse_vectors

    if not sparse_vectors or "sparse" not in sparse_vectors:

        raise VectorIndexingError(
            "Collection is missing sparse vector configuration."
        )

    required_indexes = {
        "user_type",
        "user_id",
        "session_id",
        "document_id",
        "status",
    }

    missing_indexes = required_indexes.difference(
        collection.payload_schema.keys()
    )

    if missing_indexes:

        raise VectorIndexingError(
            f"Missing required payload indexes: "
            f"{sorted(missing_indexes)}"
        )


def upsert_points(
    client: QdrantClient,
    points: list[models.PointStruct],
    collection_name: str = COLLECTION_NAME,
    batch_size: int = INDEXING_BATCH_SIZE,
) -> dict:

    if not points:

        raise VectorIndexingError(
            "No points available for indexing."
        )

    if batch_size <= 0:

        raise ValueError(
            "Batch size must be positive."
        )

    total_points = len(points)

    indexed_points = 0

    completed_batches = 0

    for start in range(
        0,
        total_points,
        batch_size,
    ):

        batch = points[
            start:start + batch_size
        ]

        batch_number = completed_batches + 1

        logger.info(
            "qdrant_indexing_batch_started",
            batch_number=batch_number,
            batch_size=len(batch),
        )

        result = client.upsert(
            collection_name=collection_name,
            points=batch,
            wait=True,
        )

        if result.status != models.UpdateStatus.COMPLETED:

            raise VectorIndexingError(
                f"Qdrant batch {batch_number} did not complete."
            )

        indexed_points += len(batch)

        completed_batches += 1

        logger.info(
            "qdrant_indexing_batch_completed",
            batch_number=batch_number,
            indexed_points=indexed_points,
            total_points=total_points,
        )

    return {
        "collection_name": collection_name,
        "total_points": total_points,
        "indexed_points": indexed_points,
        "completed_batches": completed_batches,
        "batch_size": batch_size,
    }


def activate_document(
    client: QdrantClient,
    document_identity: dict,
    collection_name: str = COLLECTION_NAME,
) -> None:

    document_filter = build_document_filter(
        document_identity,
        status="staging",
    )

    result = client.set_payload(
        collection_name=collection_name,
        payload={
            "status": "active",
        },
        points=document_filter,
        wait=True,
    )

    if result.status != models.UpdateStatus.COMPLETED:

        raise VectorIndexingError(
            "Document activation did not complete."
        )


def rollback_document(
    client: QdrantClient,
    document_identity: dict,
    collection_name: str = COLLECTION_NAME,
) -> None:

    document_filter = build_document_filter(
        document_identity
    )

    result = client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(
            filter=document_filter
        ),
        wait=True,
    )

    if result.status != models.UpdateStatus.COMPLETED:

        raise VectorIndexingError(
            "Document rollback did not complete."
        )

    logger.warning(
        "qdrant_indexing_rollback_completed",
        document_id=document_identity["document_id"],
    )