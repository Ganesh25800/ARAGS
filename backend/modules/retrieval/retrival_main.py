import time

from core.config import get_settings

from modules.retrieval.hybrid_fusion import (
    hybrid_fusion
)

from modules.retrieval.retrive_content import (
    get_content
)

from modules.retrieval.cross_encoder import (
    start_cross_encoder
)

from modules.time_caleculate.caleculate_time import (
    calculate_total_time_taken
)

from modules.retrieval.build_context import (
    context_build
)


settings = get_settings()


# ==================================================
# RETRIEVAL PIPELINE
# ==================================================

def start_retrival_pipeline(
    query: str,
    user_id: str | None,
    user_type: str,
    session_id: str | None
) -> list:

    retrive_task = {
        "top_k": settings.top_k_retrival,
        "query": query,
        "user_id": user_id,
        "user_type": user_type,
        "session_id": session_id
    }

    start = time.perf_counter()

    # ----------------------------------------------
    # Stage 1: Dense and sparse retrieval
    # ----------------------------------------------

    responses = get_content(
        **retrive_task
    )

    end1 = time.perf_counter()

    print(
        "Time taken to complete Retrieve Content: "
        f"{calculate_total_time_taken(start, end1)}"
    )

    # If no documents are available, return
    # an empty context to the generation pipeline.

    if (
        not responses["dense"].points
        and not responses["sparse"].points
    ):

        return []

    # ----------------------------------------------
    # Stage 2: Hybrid fusion
    # ----------------------------------------------

    hybrid_fusion_result = hybrid_fusion(
        dense_response=responses["dense"],
        sparse_response=responses["sparse"],
        top_k=25,
        k=60
    )

    end2 = time.perf_counter()

    print(
        "Time taken to complete Hybrid Fusion: "
        f"{calculate_total_time_taken(end1, end2)}"
    )

    if not hybrid_fusion_result:

        return []

    # ----------------------------------------------
    # Stage 3: Cross-encoder reranking
    # ----------------------------------------------

    cross_encoder_result = start_cross_encoder(
        query,
        hybrid_fusion_result
    )

    end3 = time.perf_counter()

    print(
        "Time taken to complete Cross Encoder: "
        f"{calculate_total_time_taken(end2, end3)}"
    )

    if not cross_encoder_result:

        return []

    # ----------------------------------------------
    # Stage 4: Context construction
    # ----------------------------------------------

    final_context = context_build(
        cross_encoder_result
    )

    end4 = time.perf_counter()

    print(
        "Time taken to complete Context Construction: "
        f"{calculate_total_time_taken(end3, end4)}"
    )

    print(
        "Total Retrieval Pipeline Time: "
        f"{calculate_total_time_taken(start, end4)}"
    )

    return final_context