from modules.ingestion.ingestion_main import (
    start_ingestion_pipeline
)

from modules.indexing.indexing_main import (
    start_indexing_pipeline
)

from modules.retrieval.retrival_main import (
    start_retrival_pipeline
)

from modules.generation.generation_main import (
    start_generation
)

from modules.conversations.conversation_manager import (
    get_conversation_history,
    save_conversation_exchange
)


# ==================================================
# SERVICE REGISTRY
# ==================================================

SERVICE_REGISTERED = {
    "document_ingestion": start_ingestion_pipeline,
    "chunks_indexing": start_indexing_pipeline
}


# ==================================================
# INTERNAL SERVICE ROUTER
# ==================================================

def route(task: dict):

    task_type = task.get("task_type")

    service = SERVICE_REGISTERED.get(task_type)

    if service is None:

        raise ValueError(
            f"Unsupported task: {task_type}"
        )

    parameters = task.get("parameters", {})

    return service(**parameters)


# ==================================================
# CENTRAL TASK DISPATCHER
# ==================================================

def execuite_task(task: dict) -> dict:

    type_of_task = task.get("task")

    if type_of_task == "document":

        return document_only(task)

    elif type_of_task == "question":

        return question_only(task)

    elif type_of_task == "document+question":

        return document_and_question(task)

    raise ValueError(
        f"Unsupported request type: {type_of_task}"
    )


# ==================================================
# DOCUMENT ONLY
# ==================================================

def document_only(task: dict) -> dict:

    user_id = task["user_id"]

    documents = task["documents"]

    indexing_results = []

    for document in documents:

        file_path = document["file_path"]

        # ------------------------------------------
        # Stage 1: Document ingestion
        # ------------------------------------------

        ingestion_task = {
            "task_type": "document_ingestion",
            "parameters": {
                "file_path": file_path
            }
        }

        chunked_data = route(
            ingestion_task
        )

        # ------------------------------------------
        # Stage 2: Document indexing
        # ------------------------------------------

        indexing_task = {
            "task_type": "chunks_indexing",
            "parameters": {
                "chunked_data": chunked_data,
                "user_id": None,
                "user_type": "guest",
                "session_id": user_id,
                "session_expires_at": None
            }
        }

        indexing_result = route(
            indexing_task
        )

        if indexing_result.get("status") != "completed":

            raise RuntimeError(
                "Document indexing did not complete."
            )

        indexing_results.append(
            indexing_result
        )

    return {
        "task": "document",
        "user_id": user_id,
        "document_count": len(indexing_results),
        "documents": indexing_results
    }


# ==================================================
# QUESTION ONLY
# ==================================================

def question_only(task: dict) -> dict:

    question = task["question"]

    user_id = task["user_id"]

    # ----------------------------------------------
    # Stage 1: Retrieve conversation history
    # ----------------------------------------------

    conversation_history = get_conversation_history(
        user_id=user_id
    )

    # ----------------------------------------------
    # Stage 2: Retrieve guest-owned documents
    # ----------------------------------------------

    final_retrived_result = start_retrival_pipeline(
        query=question,
        user_id=None,
        user_type="guest",
        session_id=user_id
    )

    # ----------------------------------------------
    # Stage 3: Generate context-aware response
    # ----------------------------------------------

    generation_result = start_generation(
        query=question,
        retrived_data=final_retrived_result,
        history=conversation_history,
        pending_state=None
    )

    # ----------------------------------------------
    # Stage 4: Save conversation exchange
    # ----------------------------------------------

    save_conversation_exchange(
        user_id=user_id,
        query=question,
        generation_result=generation_result
    )

    # ----------------------------------------------
    # Stage 5: Return response
    # ----------------------------------------------

    return generation_result


# ==================================================
# DOCUMENT AND QUESTION
# ==================================================

def document_and_question(task: dict) -> dict:

    # Ingest and index documents first.

    indexing_result = document_only(task)

    # Retrieve documents, load conversation history,
    # generate response and save the new exchange.

    generation_result = question_only(task)

    return {
        "task": "document+question",
        "indexing_result": indexing_result,
        "generation_result": generation_result
    }