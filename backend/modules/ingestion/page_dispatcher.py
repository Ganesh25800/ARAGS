from pathlib import Path

import structlog

from modules.ingestion.page_processor import process_page


logger = structlog.get_logger(__name__)


def process_document_pages(
    pdf_path: str | Path,
    pages_analysis: list[dict]
) -> list[dict]:

    logger.info(
        "document_page_processing_started",
        total_pages=len(pages_analysis)
    )

    page_results = []

    for page_analysis in pages_analysis:

        page_result = process_page(
            pdf_path,
            page_analysis
        )

        page_results.append(page_result)

    page_results.sort(
        key=lambda page: page["page_number"]
    )

    logger.info(
        "document_page_dispatch_completed",
        total_pages=len(page_results)
    )

    return page_results