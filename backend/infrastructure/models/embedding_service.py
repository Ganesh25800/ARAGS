from functools import lru_cache
from typing import Literal

import httpx
import numpy as np
import structlog

from core.config import get_settings


logger = structlog.get_logger(__name__)


EmbeddingTask = Literal[
    "document",
    "query",
    "clustering",
    "classification",
]


TASK_PREFIXES = {
    "document": "search_document:",
    "query": "search_query:",
    "clustering": "clustering:",
    "classification": "classification:",
}


@lru_cache(maxsize=1)
def get_embedding_http_client():

    settings = get_settings()

    return httpx.Client(
        base_url=settings.ollama_base_url,
        timeout=settings.ollama_timeout_seconds,
    )


def generate_embeddings(
    texts: list[str],
    task: EmbeddingTask = "document",
) -> list[list[float]]:

    settings = get_settings()

    if not texts:
        return []

    if task not in TASK_PREFIXES:
        raise ValueError(
            f"Unsupported embedding task: {task}"
        )

    if any(not text.strip() for text in texts):
        raise ValueError(
            "Empty text cannot be embedded"
        )

    prefix = TASK_PREFIXES[task]

    client = get_embedding_http_client()

    embeddings = []

    batch_size = settings.embedding_batch_size

    for start in range(
        0,
        len(texts),
        batch_size,
    ):

        batch = texts[
            start:start + batch_size
        ]

        prefixed_texts = [
            f"{prefix} {text}"
            for text in batch
        ]

        logger.debug(
            "embedding_batch_started",
            task=task,
            batch_size=len(batch),
            model=settings.embedding_model,
        )

        response = client.post(
            "/api/embed",
            json={
                "model": settings.embedding_model,
                "input": prefixed_texts,
                "truncate": False,
            },
        )

        response.raise_for_status()

        result = response.json()

        batch_embeddings = result.get(
            "embeddings",
            [],
        )

        if len(batch_embeddings) != len(batch):
            raise ValueError(
                "Embedding response count mismatch"
            )

        for embedding in batch_embeddings:

            vector = np.asarray(
                embedding,
                dtype=np.float32,
            )

            if vector.shape != (
                settings.embedding_dimensions,
            ):
                raise ValueError(
                    "Unexpected embedding dimensions"
                )

            if not np.isfinite(vector).all():
                raise ValueError(
                    "Embedding contains invalid values"
                )

            norm = np.linalg.norm(vector)

            if norm == 0:
                raise ValueError(
                    "Embedding has zero magnitude"
                )

            normalized_vector = vector / norm

            embeddings.append(
                normalized_vector.tolist()
            )

        logger.debug(
            "embedding_batch_completed",
            task=task,
            batch_size=len(batch_embeddings),
        )

    return embeddings


def generate_embedding(
    text: str,
    task: EmbeddingTask = "document",
) -> list[float]:

    return generate_embeddings(
        texts=[text],
        task=task,
    )[0]


def cosine_similarity(
    first_vector: list[float],
    second_vector: list[float],
) -> float:

    first = np.asarray(
        first_vector,
        dtype=np.float32,
    )

    second = np.asarray(
        second_vector,
        dtype=np.float32,
    )

    if first.shape != second.shape:
        raise ValueError(
            "Vector dimensions do not match"
        )

    denominator = (
        np.linalg.norm(first)
        * np.linalg.norm(second)
    )

    if denominator == 0:
        raise ValueError(
            "Cannot compare zero-magnitude vectors"
        )

    similarity = np.dot(
        first,
        second,
    ) / denominator

    return float(
        np.clip(similarity, -1.0, 1.0)
    )


def close_embedding_client():

    if (
        get_embedding_http_client
        .cache_info()
        .currsize
    ):

        get_embedding_http_client().close()

        get_embedding_http_client.cache_clear()