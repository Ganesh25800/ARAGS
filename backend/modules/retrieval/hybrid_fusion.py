
from qdrant_client import models
from copy import deepcopy


def calculate_rrf_score(rank: int, k: int) -> float:
    """
    Calculate the Reciprocal Rank Fusion contribution
    for an individual retrieval rank.
    """

    return 1.0 / (k + rank)


def hybrid_fusion(
    dense_response: models.QueryResponse,
    sparse_response: models.QueryResponse,
    top_k: int = 25,
    k: int = 60
) -> list[dict]:
    """
    Combine dense and sparse retrieval results using
    Reciprocal Rank Fusion (RRF).

    Args:
        dense_response: Qdrant dense retrieval response.
        sparse_response: Qdrant sparse retrieval response.
        top_k: Maximum number of fused chunks to return.
        k: Reciprocal Rank Fusion constant.

    Returns:
        List of fused chunks sorted by RRF score.
    """

    # Step 1: Validate input parameters

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if k <= 0:
        raise ValueError("RRF constant must be greater than zero.")

    if dense_response is None:
        raise ValueError("Dense response cannot be None.")

    if sparse_response is None:
        raise ValueError("Sparse response cannot be None.")

    # Step 2: Initialize fusion dictionary

    fused_chunks = {}

    retrieval_responses = {
        "dense": dense_response,
        "sparse": sparse_response
    }

    # Step 3: Process both retrieval responses

    for retrieval_type, response in retrieval_responses.items():

        seen_point_ids = set()

        for rank, point in enumerate(response.points, start=1):

            point_id = str(point.id)

            # Prevent duplicate contributions from
            # the same retrieval method.

            if point_id in seen_point_ids:
                continue

            seen_point_ids.add(point_id)

            # Calculate the RRF contribution.

            rrf_score = calculate_rrf_score(
                rank=rank,
                k=k
            )

            # Step 4: Register a new unique chunk.

            if point_id not in fused_chunks:

                payload = point.payload or {}

                text = payload.get("text")
                metadata = payload.get("metadata")

                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"Invalid text for point {point_id}"
                    )

                if not isinstance(metadata, dict):
                    raise ValueError(
                        f"Invalid metadata for point {point_id}"
                    )

                fused_chunks[point_id] = {
                    "point_id": point_id,
                    "rrf_score": 0.0,
                    "fusion_rank": 0,
                    "payload": {
                        "text": text,
                        "metadata": deepcopy(metadata)
                    }
                }

            # Step 5: Accumulate RRF contributions.
            #
            # If a chunk appears in both dense and sparse
            # retrieval, both contributions are added.

            fused_chunks[point_id]["rrf_score"] += rrf_score

    # Step 6: Sort unique chunks by descending RRF score.
    #
    # Point ID is used as a deterministic tie-breaker.

    ranked_chunks = sorted(
        fused_chunks.values(),
        key=lambda chunk: (
            -chunk["rrf_score"],
            chunk["point_id"]
        )
    )

    # Step 7: Assign fusion ranks.

    for fusion_rank, chunk in enumerate(ranked_chunks, start=1):

        chunk["fusion_rank"] = fusion_rank

    # Step 8: Select the top K fused chunks.

    final_chunks = ranked_chunks[:top_k]

    return final_chunks
