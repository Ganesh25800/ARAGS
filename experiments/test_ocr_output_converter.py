import json

from pathlib import Path

from backend.modules.ingestion.extractors.advanced_ocr.ocr_output_converter import (
    convert_paddle_ocr_result
)


def main():

    benchmark_path = Path("paddle_ocr_benchmark.json")

    benchmark = json.loads(
        benchmark_path.read_text(encoding="utf-8")
    )

    converted_pages = []

    for page in benchmark["pages"]:

        paddle_result = {
            "engine": "paddleocr",
            "model": page.get("model", "PP-OCRv5"),
            "language": page.get("language", "en"),
            "lines": page["lines"],
            "processing_time_ms": page["inference_time_ms"]
        }

        result = convert_paddle_ocr_result(
            paddle_result=paddle_result,
            page_number=page["page_number"],
            render_metadata=page["render_metadata"]
        )

        converted_pages.append(result)

        print(
            f"Page {result['page_number']} | "
            f"Blocks: {result['statistics']['block_count']} | "
            f"Confidence: "
            f"{result['ocr_metadata']['average_confidence']} | "
            f"Status: {result['status']}"
        )

    output_path = Path("converted_paddle_ocr_result.json")

    output_path.write_text(
        json.dumps(
            converted_pages,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(f"\nConverted pages: {len(converted_pages)}")
    print(f"Output saved to: {output_path}")


if __name__ == "__main__":
    main()