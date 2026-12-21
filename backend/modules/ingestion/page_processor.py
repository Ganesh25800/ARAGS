from pathlib import Path

import structlog

from modules.ingestion.extractors.native_text_extractor import extract_native_text
from modules.ingestion.extractors.ocr_extractor import (
    extract_ocr_text
)

logger = structlog.get_logger(__name__)


def process_page(
    pdf_path: str | Path, page_analysis: dict) -> dict:

    page_number = page_analysis["page_number"]
    page_type = page_analysis["page_type"]
    treatments = page_analysis["recommended_treatments"]

    logger.info(
        "page_processing_started",
        page_number=page_number,
        page_type=page_type
    )

    page_result = {
        "page_number": page_number,
        "page_type": page_type,
        "dimensions": page_analysis.get("dimensions"),
        "recommended_treatments": treatments,
        "content": {
            "native_text": None,
            "ocr_text": None,
            "tables": None,
            "images": None,
            "graphics": None,
            "visual_layout": None
        },
        "completed_treatments": [],
        "pending_treatments": list(treatments),
        "warnings": list(
            page_analysis.get("warnings", [])
        ),
        "status": "pending_extraction"
    }

    # Skip blank pages
    if "skip_page" in treatments:

        page_result["completed_treatments"].append("skip_page")

        page_result["pending_treatments"].remove("skip_page")

        page_result["status"] = "skipped"

        return page_result

    # Native text extraction
    if "native_text_extraction" in treatments:

        native_result = extract_native_text(
            page_analysis
        )

        page_result["content"]["native_text"] = (
            native_result
        )

        page_result["completed_treatments"].append(
            "native_text_extraction"
        )

        page_result["pending_treatments"].remove(
            "native_text_extraction"
        )

    # Full-page OCR extraction

    if "full_page_ocr" in treatments:

        try:

            ocr_result = extract_ocr_text(
                pdf_path,
                page_analysis
            )

            page_result["content"]["ocr_text"] = (
                ocr_result
            )

            page_result["warnings"].extend(
                ocr_result["warnings"]
            )

            if ocr_result["status"] == "extracted":

                page_result["completed_treatments"].append(
                    "full_page_ocr"
                )

                page_result["pending_treatments"].remove(
                    "full_page_ocr"
                )

        except Exception as error:

            page_result["warnings"].append(
                f"OCR failed: {type(error).__name__}"
            )

            logger.error(
                "ocr_extraction_failed",
                page_number=page_number,
                error_type=type(error).__name__
            )    

    # Determine current processing status
    if not page_result["pending_treatments"]:

        page_result["status"] = "completed"

    elif page_result["completed_treatments"]:

        page_result["status"] = "partially_processed"

    logger.info(
        "page_processing_finished",
        page_number=page_number,
        status=page_result["status"],
        completed_treatments=len(
            page_result["completed_treatments"]
        ),
        pending_treatments=len(
            page_result["pending_treatments"]
        )
    )

    return page_result