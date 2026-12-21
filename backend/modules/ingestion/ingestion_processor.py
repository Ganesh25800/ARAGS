from pathlib import Path
from time import perf_counter

import structlog

from core.config import get_settings

from modules.ingestion.page_dispatcher import (
    process_document_pages,
)

from modules.ingestion.extractors.advanced_ocr.advanced_ocr_processor import (
    start_advanced_ocr,
)

from modules.ingestion.extractors.advanced_ocr.ocr_result_evaluator import (
    identify_low_confidence_pages,
    merge_ocr_results,
)


logger = structlog.get_logger(__name__)
settings = get_settings()


def start_ingestion(
    pdf_path: str | Path,
    analyzed_result: dict
) -> dict:

    start_time = perf_counter()

    logger.info("document_ingestion_started")

    # Stage 1: Primary page processing.
    primary_start = perf_counter()

    processed_pages = process_document_pages(
        pdf_path,
        analyzed_result["pages"]
    )

    primary_processing_time_ms = round(
        (perf_counter() - primary_start) * 1000,
        2
    )

    # Stage 2: Identify pages requiring secondary OCR.
    selected_pages = identify_low_confidence_pages(
        processed_pages
    )

    selected_page_numbers = [
        page["page_number"]
        for page in selected_pages
    ]

    logger.info(
        "ocr_quality_evaluation_finished",
        selected_pages=selected_page_numbers,
        total_selected_pages=len(selected_pages)
    )

    # Stage 3: Secondary OCR processing.
    advanced_results = []
    advanced_processing_time_ms = 0.0

    advanced_enabled = (
        settings.ocr_advanced_processing_enabled
        and settings.ocr_secondary_engine_enabled
    )

    if advanced_enabled and selected_pages:

        advanced_start = perf_counter()

        advanced_results = start_advanced_ocr(
            pdf_path=pdf_path,
            selected_pages=selected_pages
        )

        # Stage 4: Merge selected OCR results.
        processed_pages = merge_ocr_results(
            processed_pages=processed_pages,
            advanced_results=advanced_results
        )

        advanced_processing_time_ms = round(
            (perf_counter() - advanced_start) * 1000,
            2
        )

    # Stage 5: Generate processing statistics.
    paddle_selected_pages = []
    tesseract_selected_pages = []
    acceptable_pages = []
    needs_review_pages = []
    failed_pages = []

    for page in processed_pages:

        quality = page.get("ocr_quality")

        if quality is None:
            continue

        page_number = page["page_number"]
        engine = quality.get("engine")
        quality_status = quality.get("quality_status")

        if engine == "paddleocr":
            paddle_selected_pages.append(page_number)

        elif engine == "tesseract":
            tesseract_selected_pages.append(page_number)

        if quality_status == "acceptable":
            acceptable_pages.append(page_number)

        elif quality_status == "needs_review":
            needs_review_pages.append(page_number)

        elif quality_status == "failed":
            failed_pages.append(page_number)

    successful_advanced_pages = [
        result["page_number"]
        for result in advanced_results
        if result["status"] == "processed"
    ]

    failed_advanced_pages = [
        result["page_number"]
        for result in advanced_results
        if result["status"] == "failed"
    ]

    total_processing_time_ms = round(
        (perf_counter() - start_time) * 1000,
        2
    )

    # Stage 6: Construct final document result.
    final_result = {
        "document_metadata": analyzed_result[
            "document_metadata"
        ],
        "pages": processed_pages,
        "processing_summary": {
            "total_pages": len(processed_pages),

            "ocr_confidence_threshold": (
                settings.ocr_confidence_threshold
            ),

            "ocr_engines": {
                "primary": "tesseract",
                "secondary": "paddleocr"
            },

            "advanced_ocr": {
                "enabled": advanced_enabled,
                "selected_pages": selected_page_numbers,
                "total_selected_pages": len(
                    selected_page_numbers
                ),
                "total_attempted_pages": len(
                    advanced_results
                ),
                "successfully_processed_pages": (
                    successful_advanced_pages
                ),
                "total_processed_pages": len(
                    successful_advanced_pages
                ),
                "failed_processing_pages": (
                    failed_advanced_pages
                )
            },

            "ocr_engine_selection": {
                "tesseract_pages": (
                    tesseract_selected_pages
                ),
                "total_tesseract_pages": len(
                    tesseract_selected_pages
                ),
                "paddleocr_pages": paddle_selected_pages,
                "total_paddleocr_pages": len(
                    paddle_selected_pages
                )
            },

            "ocr_quality_summary": {
                "acceptable_pages": acceptable_pages,
                "total_acceptable_pages": len(
                    acceptable_pages
                ),
                "needs_review_pages": needs_review_pages,
                "total_needs_review_pages": len(
                    needs_review_pages
                ),
                "failed_pages": failed_pages,
                "total_failed_pages": len(failed_pages)
            },

            "performance": {
                "primary_processing_time_ms": (
                    primary_processing_time_ms
                ),
                "advanced_processing_time_ms": (
                    advanced_processing_time_ms
                ),
                "total_processing_time_ms": (
                    total_processing_time_ms
                )
            }
        }
    }

    logger.info(
        "document_ingestion_finished",
        total_pages=len(processed_pages),
        paddleocr_pages=len(paddle_selected_pages),
        acceptable_pages=len(acceptable_pages),
        needs_review_pages=len(needs_review_pages),
        failed_pages=len(failed_pages),
        processing_time_ms=total_processing_time_ms
    )

    return final_result