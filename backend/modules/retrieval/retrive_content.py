from infrastructure.models.embedding_service import (
    generate_embedding
)

from infrastructure.vectorstore.qdrant_client import (
    get_qdrant_client
)

from modules.indexing.sparse_embedding_service import (
    generate_sparse_embedding
)

from qdrant_client import models


# ==================================================
# RETRIEVE DOCUMENT CONTENT
# ==================================================

def get_content(
    top_k: int,
    query: str,
    user_id: str | None,
    user_type: str,
    session_id: str | None
) -> dict:

    # Identify the document ownership filter.

    if user_type == "registered":

        query_filter = generate_query_filter_for_registered(
            user_id
        )

    elif user_type == "guest":

        query_filter = generate_query_filter_for_guest(
            session_id
        )

    else:

        raise ValueError(
            f"Unsupported user type: {user_type}"
        )

    client = get_qdrant_client()

    # Generate dense and sparse query embeddings.

    query_embeddings = {
        "dense": generate_embedding(
            query,
            task="query"
        ),

        "sparse": generate_sparse_embedding(
            query
        )
    }

    responses = {}

    # Execute dense and sparse retrieval.

    for using, query_embedding in query_embeddings.items():

        response = client.query_points(
            collection_name="documents",
            query=query_embedding,
            using=using,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=False
        )

        responses[using] = response

    return responses


# ==================================================
# REGISTERED USER FILTER
# ==================================================

def generate_query_filter_for_registered(
    user_id: str | None
):

    if not user_id:

        raise ValueError(
            "User ID is required for registered users."
        )

    return models.Filter(
        must=[
            models.FieldCondition(
                key="user_id",
                match=models.MatchValue(
                    value=user_id
                )
            ),

            models.FieldCondition(
                key="user_type",
                match=models.MatchValue(
                    value="registered"
                )
            ),

            models.FieldCondition(
                key="status",
                match=models.MatchValue(
                    value="active"
                )
            )
        ]
    )


# ==================================================
# GUEST USER FILTER
# ==================================================

def generate_query_filter_for_guest(
    session_id: str | None
):

    if not session_id:

        raise ValueError(
            "Session ID is required for guest users."
        )

    return models.Filter(
        must=[
            models.FieldCondition(
                key="session_id",
                match=models.MatchValue(
                    value=session_id
                )
            ),

            models.FieldCondition(
                key="user_type",
                match=models.MatchValue(
                    value="guest"
                )
            ),

            models.FieldCondition(
                key="status",
                match=models.MatchValue(
                    value="active"
                )
            )
        ]
    )