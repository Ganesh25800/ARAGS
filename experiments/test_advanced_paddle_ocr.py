import json

from pathlib import Path

from backend.modules.ingestion.extractors.advanced_ocr.advanced_ocr_processor import (
    process_paddle_ocr_page,
)


def main():

    pdf_path = Path(
        "tests/ingestion_test_sample_pdfs/company_test2.pdf"
    )

    result = process_paddle_ocr_page(
        pdf_path=pdf_path,
        page_number=119
    )

    output_path = Path(
        "advanced_paddle_ocr_test.json"
    )

    output_path.write_text(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("Page:", result["page_number"])
    print("Status:", result["status"])
    print("Statistics:", result["statistics"])
    print("OCR metadata:", result["ocr_metadata"])


if __name__ == "__main__":
    main()