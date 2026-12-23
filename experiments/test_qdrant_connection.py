from backend.infrastructure.vectorstore.qdrant_client import (
    get_qdrant_client,
    check_qdrant_connection,
    close_qdrant_client,
)


def main():

    print("\n===== QDRANT CONNECTION TEST =====\n")

    try:
        connection_status = check_qdrant_connection()

        print("Connection successful:", connection_status)

        assert connection_status, "Qdrant connection failed"

        client1 = get_qdrant_client()
        client2 = get_qdrant_client()

        print("Client cache working:", client1 is client2)

        assert client1 is client2, "Client cache failed"

        collections = client1.get_collections()

        print("Available collections:", collections)

        print("\nAll connection tests passed.")

    finally:
        close_qdrant_client()


if __name__ == "__main__":
    main()