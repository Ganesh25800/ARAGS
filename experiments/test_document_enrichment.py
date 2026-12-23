import json
from pathlib import Path

from backend.modules.ingestion.document_enrichment import (
    enrich_document,
)


def main():

    pdf_path = Path(
        "tests/ingestion_test_sample_pdfs/company_test2.pdf"
    )

    input_path = Path(
        "pdf_analysis.json"
    )

    ingestion_result = json.loads(
        input_path.read_text(encoding="utf-8")
    )

    result = enrich_document(
        pdf_path=pdf_path,
        ingestion_result=ingestion_result,
        asset_directory=Path(
            "storage/experiments/company_test2/assets"
        )
    )

    output_path = Path(
        "enriched_ingestion_result.json"
    )

    output_path.write_text(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nDocument enrichment summary:")

    print(
        json.dumps(
            result["processing_summary"][
                "document_enrichment"
            ],
            indent=4
        )
    )

    print(
        "\nDocument language analysis:",
        result["document_metadata"][
            "language_analysis"
        ]
    )

    assert len(result["pages"]) == 120

    assert [
        page["page_number"]
        for page in result["pages"]
    ] == list(range(1, 121))

    for page in result["pages"]:

        assert "cleaned_content" in page

        for block_id in page[
            "cleaned_content"
        ]["retained_block_ids"]:

            assert isinstance(block_id, str)

    print("\nAll basic assertions passed.")

    print(f"JSON saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()