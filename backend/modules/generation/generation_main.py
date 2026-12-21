import json
import time

from langchain_core.messages import BaseMessage

from modules.generation.generate_prompt import (
    generate_system_prompt
)

from modules.retrieval.cache_model import (
    get_gemma_model
)

from modules.generation.response_schema import (
    GenerationResponse
)

from modules.time_caleculate.caleculate_time import (
    calculate_total_time_taken
)


# ==================================================
# GENERATION PIPELINE
# ==================================================

def start_generation(
    query: str,
    retrived_data: list,
    history: list[BaseMessage] | None = None,
    pending_state: str | None = None
) -> dict:

    start = time.perf_counter()

    # ----------------------------------------------
    # Stage 1: Prepare retrieved evidence
    # ----------------------------------------------

    serialized_context = json.dumps(
        retrived_data,
        ensure_ascii=False,
        separators=(",", ":")
    )

    # ----------------------------------------------
    # Stage 2: Prepare conversation history
    # ----------------------------------------------

    conversation_history = (
        history if history is not None else []
    )

    print(
        "Conversation history messages: "
        f"{len(conversation_history)}"
    )

    # ----------------------------------------------
    # Stage 3: Generate prompt
    # ----------------------------------------------

    generated_prompt = generate_system_prompt(
        query=query,
        context=serialized_context,
        history=conversation_history,
        pending_state=pending_state
    )

    # ----------------------------------------------
    # Stage 4: Get cached LLM
    # ----------------------------------------------

    model = get_gemma_model()

    # ----------------------------------------------
    # Stage 5: Configure structured output
    # ----------------------------------------------

    structured_model = model.with_structured_output(
        GenerationResponse,
        method="json_schema"
    )

    # ----------------------------------------------
    # Stage 6: Generate response
    # ----------------------------------------------

    response = structured_model.invoke(
        generated_prompt
    )

    # ----------------------------------------------
    # Stage 7: Convert response into dictionary
    # ----------------------------------------------

    final_response = response.model_dump(
        mode="json"
    )

    end = time.perf_counter()

    print(
        "Time taken to complete Generation: "
        f"{calculate_total_time_taken(start, end)}"
    )

    # ----------------------------------------------
    # Stage 8: Return generated response
    # ----------------------------------------------

    return final_response