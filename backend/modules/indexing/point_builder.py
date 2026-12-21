from qdrant_client import models

from modules.indexing.document_identifier import (
    generate_point_id,
)


def build_qdrant_points(
    chunks: list[dict],
    payloads: list[dict],
    embedding_result: dict,
    document_identity: dict,
) -> list[models.PointStruct]:

    dense_embeddings = embedding_result[
        "dense_embeddings"
    ]

    sparse_embeddings = embedding_result[
        "sparse_embeddings"
    ]

    total_chunks = len(chunks)

    if not (
        len(payloads)
        == len(dense_embeddings)
        == len(sparse_embeddings)
        == total_chunks
    ):

        raise ValueError(
            "Chunk, payload and embedding counts do not match."
        )

    points = []

    seen_point_ids = set()

    for index, chunk in enumerate(chunks):

        point_id = generate_point_id(
            document_id=document_identity["document_id"],
            chunk_id=chunk["chunk_id"],
            user_type=document_identity["user_type"],
            owner_id=document_identity["owner_id"],
            indexing_id=document_identity["indexing_id"],
        )

        if point_id in seen_point_ids:

            raise ValueError(
                "Duplicate Qdrant point ID detected."
            )

        seen_point_ids.add(point_id)

        point = models.PointStruct(

            id=point_id,

            vector={

                "dense": [
                    float(value)
                    for value in dense_embeddings[index]
                ],

                "sparse": sparse_embeddings[index],

            },

            payload=payloads[index],
        )

        points.append(point)

    return points