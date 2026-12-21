from qdrant_client import QdrantClient, models


# ==========================================
# Qdrant Configuration
# ==========================================

QDRANT_URL = "http://127.0.0.1:6333"

EMBEDDING_DIMENSIONS = 768

COLLECTIONS = [
    "documents",
    "public_knowledge",
]


# ==========================================
# Payload Index Configuration
# ==========================================

DOCUMENT_PAYLOAD_INDEXES = {
    "user_id": models.PayloadSchemaType.KEYWORD,
    "user_type": models.PayloadSchemaType.KEYWORD,
    "session_id": models.PayloadSchemaType.KEYWORD,
    "document_id": models.PayloadSchemaType.KEYWORD,
    "document_version": models.PayloadSchemaType.INTEGER,
    "document_checksum": models.PayloadSchemaType.KEYWORD,
    "status": models.PayloadSchemaType.KEYWORD,
    "created_at": models.PayloadSchemaType.DATETIME,
    "expires_at": models.PayloadSchemaType.DATETIME,
    "metadata.language": models.PayloadSchemaType.KEYWORD,
}


PUBLIC_PAYLOAD_INDEXES = {
    "document_id": models.PayloadSchemaType.KEYWORD,
    "document_version": models.PayloadSchemaType.INTEGER,
    "document_checksum": models.PayloadSchemaType.KEYWORD,
    "status": models.PayloadSchemaType.KEYWORD,
    "created_at": models.PayloadSchemaType.DATETIME,
    "metadata.language": models.PayloadSchemaType.KEYWORD,
}


# ==========================================
# Collection Creation
# ==========================================

def create_collection(
    client: QdrantClient,
    collection_name: str,
):

    if client.collection_exists(collection_name):

        print(
            f"[SKIPPED] Collection already exists: "
            f"{collection_name}"
        )

        return

    client.create_collection(
        collection_name=collection_name,

        vectors_config={
            "dense": models.VectorParams(
                size=EMBEDDING_DIMENSIONS,
                distance=models.Distance.COSINE,
            )
        },

        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                index=models.SparseIndexParams(
                    on_disk=False
                )
            )
        },
    )

    print(f"[CREATED] Collection: {collection_name}")


# ==========================================
# Payload Index Creation
# ==========================================

def create_payload_indexes(
    client: QdrantClient,
    collection_name: str,
    payload_indexes: dict,
):

    collection_info = client.get_collection(
        collection_name=collection_name
    )

    existing_indexes = collection_info.payload_schema

    for field_name, field_schema in payload_indexes.items():

        if field_name in existing_indexes:

            print(
                f"[SKIPPED] Index already exists: "
                f"{collection_name}.{field_name}"
            )

            continue

        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=field_schema,
            wait=True,
        )

        print(
            f"[CREATED] Payload index: "
            f"{collection_name}.{field_name}"
        )


# ==========================================
# Collection Verification
# ==========================================

def verify_collection(
    client: QdrantClient,
    collection_name: str,
):

    collection = client.get_collection(
        collection_name=collection_name
    )

    print(f"\nCollection: {collection_name}")
    print(f"Status: {collection.status}")
    print(f"Points: {collection.points_count}")
    print(f"Dense vectors: {collection.config.params.vectors}")
    print(
        f"Sparse vectors: "
        f"{collection.config.params.sparse_vectors}"
    )
    print(
        f"Payload indexes: "
        f"{list(collection.payload_schema.keys())}"
    )


# ==========================================
# Main Initialization
# ==========================================

def setup_qdrant():

    client = QdrantClient(
        url=QDRANT_URL,
        timeout=30,
    )

    try:

        print("\nConnecting to Qdrant...")

        client.get_collections()

        print("[SUCCESS] Qdrant connection established\n")

        for collection_name in COLLECTIONS:

            create_collection(
                client,
                collection_name,
            )

            payload_indexes = (
                DOCUMENT_PAYLOAD_INDEXES
                if collection_name == "documents"
                else PUBLIC_PAYLOAD_INDEXES
            )

            create_payload_indexes(
                client,
                collection_name,
                payload_indexes,
            )

        print("\nVerifying collections...")

        for collection_name in COLLECTIONS:

            verify_collection(
                client,
                collection_name,
            )

        print("\n[SUCCESS] Qdrant initialization completed.")

    finally:

        client.close()


if __name__ == "__main__":

    setup_qdrant()