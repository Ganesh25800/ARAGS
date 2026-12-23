import json

from pathlib import Path

from backend.core.config import get_settings

from backend.infrastructure.models.embedding_service import (
    close_embedding_client,
)

from backend.modules.ingestion.chunking.chunking_main import (
    start_chunking,
)


def main():

    settings = get_settings()

    input_path = Path(
        "enriched_ingestion_result.json"
    )

    output_path = Path(
        "chunked_ingestion_result.json"
    )

    if not input_path.exists():

        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    print("\nLoading enriched document...")

    enriched_document = json.loads(
        input_path.read_text(
            encoding="utf-8"
        )
    )

    print(
        "Total input pages:",
        len(enriched_document["pages"]),
    )

    print("\nStarting document chunking...\n")

    try:

        result = start_chunking(
            enriched_document
        )

    finally:

        close_embedding_client()

    chunks = result["chunks"]

    summary = result[
        "processing_summary"
    ]["chunking"]

    print("\n" + "=" * 60)

    print("CHUNKING SUMMARY")

    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False,
        )
    )

    assert len(chunks) > 0

    assert summary["validation"]["is_valid"]

    assert summary["oversized_chunks"] == 0

    assert (
        summary["validation"][
            "missing_source_units"
        ] == 0
    )

    assert (
        summary["validation"][
            "unexpected_source_units"
        ] == 0
    )

    assert len({
        chunk["chunk_id"]
        for chunk in chunks
    }) == len(chunks)

    for chunk in chunks:

        assert chunk["text"].strip()

        assert (
            chunk["metadata"][
                "embedding_token_count"
            ]
            <= settings.chunk_max_tokens
        )

        assert chunk["metadata"][
            "source_references"
        ]

        assert "embedding" not in chunk

        assert "vector" not in chunk

    output_path.write_text(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)

    print("FIRST THREE CHUNKS")

    print("=" * 60)

    for chunk in chunks[:3]:

        metadata = chunk["metadata"]

        print(
            "\nChunk:",
            chunk["chunk_index"],
        )

        print(
            "Pages:",
            metadata["page_numbers"],
        )

        print(
            "Heading:",
            metadata["heading_path"],
        )

        print(
            "Tokens:",
            metadata["embedding_token_count"],
        )

        print(
            "Content type:",
            metadata["content_type"],
        )

        print(
            "Text:\n",
            chunk["text"],
        )

        print("-" * 60)

    print("\nAll basic assertions passed.")

    print(
        "Output:",
        output_path.resolve(),
    )


if __name__ == "__main__":
    main()