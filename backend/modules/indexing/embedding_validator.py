import math

from numbers import Real

from qdrant_client import models

import structlog


logger = structlog.get_logger(__name__)


class EmbeddingValidationError(ValueError):
    """Raised when generated embeddings are invalid."""


def validate_dense_embedding(
    embedding: list,
    expected_dimensions: int,
    position: int,
) -> None:

    if len(embedding) != expected_dimensions:

        raise EmbeddingValidationError(
            f"Dense embedding {position} has "
            f"{len(embedding)} dimensions. "
            f"Expected {expected_dimensions}."
        )

    for value in embedding:

        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
        ):

            raise EmbeddingValidationError(
                f"Dense embedding {position} "
                "contains an invalid value."
            )

    norm = math.sqrt(
        sum(
            float(value) ** 2
            for value in embedding
        )
    )

    if not math.isfinite(norm) or norm <= 0:

        raise EmbeddingValidationError(
            f"Dense embedding {position} "
            "has an invalid norm."
        )


def validate_sparse_embedding(
    embedding: models.SparseVector,
    position: int,
) -> None:

    if not isinstance(
        embedding,
        models.SparseVector,
    ):

        raise EmbeddingValidationError(
            f"Sparse embedding {position} has an invalid type."
        )

    indices = embedding.indices

    values = embedding.values

    if not indices or not values:

        raise EmbeddingValidationError(
            f"Sparse embedding {position} is empty."
        )

    if len(indices) != len(values):

        raise EmbeddingValidationError(
            f"Sparse embedding {position} has "
            "mismatched indices and values."
        )

    if indices != sorted(set(indices)):

        raise EmbeddingValidationError(
            f"Sparse embedding {position} contains "
            "duplicate or unsorted indices."
        )

    for index in indices:

        if type(index) is not int or not 0 <= index < 2 ** 32:

            raise EmbeddingValidationError(
                f"Sparse embedding {position} "
                "contains an invalid index."
            )

    for value in values:

        if (
            not isinstance(value, Real)
            or not math.isfinite(value)
            or value <= 0
        ):

            raise EmbeddingValidationError(
                f"Sparse embedding {position} "
                "contains an invalid weight."
            )


def validate_embeddings(
    embedding_result: dict,
    expected_count: int,
    expected_dimensions: int = 768,
) -> dict:

    dense_embeddings = embedding_result[
        "dense_embeddings"
    ]

    sparse_embeddings = embedding_result[
        "sparse_embeddings"
    ]

    if len(dense_embeddings) != expected_count:

        raise EmbeddingValidationError(
            "Dense embedding count does not match chunk count."
        )

    if len(sparse_embeddings) != expected_count:

        raise EmbeddingValidationError(
            "Sparse embedding count does not match chunk count."
        )

    for position, embedding in enumerate(
        dense_embeddings
    ):

        validate_dense_embedding(
            embedding,
            expected_dimensions,
            position,
        )

    for position, embedding in enumerate(
        sparse_embeddings
    ):

        validate_sparse_embedding(
            embedding,
            position,
        )

    total_sparse_features = sum(
        len(embedding.indices)
        for embedding in sparse_embeddings
    )

    result = {
        "is_valid": True,
        "dense_embedding_count": len(dense_embeddings),
        "sparse_embedding_count": len(sparse_embeddings),
        "dense_dimensions": expected_dimensions,
        "total_sparse_features": total_sparse_features,
        "average_sparse_features": round(
            total_sparse_features / expected_count,
            2,
        ),
        "validation_errors": 0,
    }

    logger.info(
        "indexing_embedding_validation_completed",
        **result,
    )

    return result