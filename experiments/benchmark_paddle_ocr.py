import json

from pathlib import Path
from statistics import mean
from time import perf_counter

from backend.modules.ingestion.extractors.ocr_extractor import (
    render_pdf_page
)

from backend.modules.ingestion.extractors.advanced_ocr.paddle_ocr_engine import (
    get_paddle_ocr_engine,
    perform_paddle_ocr
)


def benchmark_paddle_ocr(
    pdf_path: str | Path,
    page_numbers: list[int]
) -> dict:

    total_start = perf_counter()

    model_start = perf_counter()

    get_paddle_ocr_engine()

    model_loading_time_ms = round(
        (perf_counter() - model_start) * 1000,
        2
    )

    page_results = []

    for page_number in page_numbers:

        page_start = perf_counter()

        image, render_metadata = render_pdf_page(
            pdf_path,
            page_number
        )

        result = perform_paddle_ocr(image)

        lines = result["lines"]

        full_text = "\n".join(
            line["text"]
            for line in lines
        )

        confidences = [
            line["confidence"]
            for line in lines
        ]

        average_confidence = (
            round(mean(confidences), 2)
            if confidences
            else None
        )

        page_processing_time_ms = round(
            (perf_counter() - page_start) * 1000,
            2
        )

        page_result = {
            "page_number": page_number,
            "engine": result["engine"],
            "model": result["model"],
            "language": result["language"],
            "average_confidence": average_confidence,
            "character_count": len(full_text),
            "word_count": len(full_text.split()),
            "line_count": len(lines),
            "inference_time_ms": result[
                "processing_time_ms"
            ],
            "total_page_time_ms": (
                page_processing_time_ms
            ),
            "text": full_text,
            "lines": lines,
            "render_metadata": render_metadata
        }

        page_results.append(page_result)

        print(
            f"Page {page_number} | "
            f"Confidence: {average_confidence} | "
            f"Characters: {len(full_text)} | "
            f"Time: {page_processing_time_ms} ms"
        )

    total_time_ms = round(
        (perf_counter() - total_start) * 1000,
        2
    )

    return {
        "pdf_path": str(pdf_path),
        "engine": "paddleocr",
        "total_pages_processed": len(page_results),
        "model_loading_time_ms": model_loading_time_ms,
        "total_processing_time_ms": total_time_ms,
        "average_page_time_ms": (
            round(
                mean(
                    page["total_page_time_ms"]
                    for page in page_results
                ),
                2
            )
            if page_results
            else None
        ),
        "pages": page_results
    }


if __name__ == "__main__":

    pdf_path = input(
        "Enter PDF file path: "
    ).strip()

    selected_pages = [
        112, 113, 114, 115,
        116, 118, 119, 120
    ]

    result = benchmark_paddle_ocr(
        pdf_path,
        selected_pages
    )

    output_path = Path(
        "paddle_ocr_benchmark.json"
    )

    output_path.write_text(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(
        f"\nBenchmark saved to: {output_path}"
    )