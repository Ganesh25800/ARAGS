import structlog

from infrastructure.models.embedding_service import (
    generate_embeddings,
)

from modules.indexing.sparse_embedding_service import (
    generate_sparse_embeddings,
    SPARSE_EMBEDDING_VERSION,
)


logger = structlog.get_logger(__name__)


def prepare_embedding_inputs(
    chunks: list[dict],
) -> list[str]:

    texts = []

    for chunk in chunks:

        text = chunk["text"]

        if not text.strip():
            raise ValueError(
                "Embedding input contains empty text."
            )

        texts.append(text)

    return texts


def process_embeddings(
    chunks: list[dict],
) -> dict:

    texts = prepare_embedding_inputs(
        chunks
    )

    logger.info(
        "indexing_dense_embeddings_started",
        total_chunks=len(texts),
    )

    dense_embeddings = generate_embeddings(
        texts,
        task="document",
    )

    # Convert NumPy arrays if the shared
    # embedding service returns them.

    if hasattr(dense_embeddings, "tolist"):

        dense_embeddings = dense_embeddings.tolist()

    else:

        dense_embeddings = [
            vector.tolist()
            if hasattr(vector, "tolist")
            else list(vector)
            for vector in dense_embeddings
        ]

    logger.info(
        "indexing_dense_embeddings_completed",
        total_embeddings=len(dense_embeddings),
    )

    logger.info(
        "indexing_sparse_embeddings_started",
        total_chunks=len(texts),
    )

    sparse_embeddings = generate_sparse_embeddings(
        texts
    )

    logger.info(
        "indexing_sparse_embeddings_completed",
        total_embeddings=len(sparse_embeddings),
    )

    return {
        "dense_embeddings": dense_embeddings,
        "sparse_embeddings": sparse_embeddings,
        "total_embeddings": len(texts),
        "sparse_embedding_version": SPARSE_EMBEDDING_VERSION,
    }