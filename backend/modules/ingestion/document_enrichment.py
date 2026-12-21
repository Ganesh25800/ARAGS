
from collections import Counter
from pathlib import Path
from time import perf_counter

import pymupdf
import structlog

from core.config import get_settings

from modules.ingestion.extractors.native_table_extractor import (
    extract_native_tables,
)

from modules.ingestion.extractors.scanned_table_extractor import (
    extract_scanned_tables,
)

from modules.ingestion.extractors.image_extractor import (
    extract_page_images,
)

from modules.ingestion.extractors.graphics_extractor import (
    extract_vector_graphics,
)

from modules.ingestion.processors.visual_layout_processor import (
    reconstruct_visual_layout,
)

from modules.ingestion.processors.language_detector import (
    detect_page_languages,
    detect_document_languages,
)

from modules.ingestion.processors.structure_reconstructor import (
    reconstruct_document_structure,
)

from modules.ingestion.processors.document_normalizer import (
    normalize_document,
)

from modules.ingestion.processors.document_cleaner import (
    clean_document,
)
from modules.ingestion.extractors.selective_ocr_extractor import (
    extract_selective_ocr,
)

logger = structlog.get_logger(__name__)

ENRICHMENT_VERSION = "2.0"


def register_treatment(
    page: dict,
    treatment: str,
):
    """
    Register a treatment if it has not already
    been completed or scheduled.
    """

    pending = page["pending_treatments"]

    completed = page["completed_treatments"]

    if (
        treatment not in pending
        and treatment not in completed
    ):
        pending.append(treatment)


def complete_treatment(
    page: dict,
    treatment: str,
):
    """
    Mark a treatment as successfully completed.
    """

    pending = page["pending_treatments"]

    completed = page["completed_treatments"]

    if treatment in pending:
        pending.remove(treatment)

    if treatment not in completed:
        completed.append(treatment)


def skip_treatment(
    page: dict,
    treatment: str,
    reason: str,
):
    """
    Record a deliberately skipped treatment
    separately from completed treatments.
    """

    pending = page["pending_treatments"]

    if treatment in pending:
        pending.remove(treatment)

    skipped = page.setdefault(
        "skipped_treatments",
        [],
    )

    record = {
        "treatment": treatment,
        "reason": reason,
    }

    if record not in skipped:
        skipped.append(record)


def update_page_status(page: dict):
    """
    Determine page processing status from its
    completed and pending treatments.
    """

    if page["status"] == "skipped":
        return

    if not page["pending_treatments"]:
        page["status"] = "completed"

    elif page["completed_treatments"]:
        page["status"] = "partially_processed"

    else:
        page["status"] = "pending_extraction"


def run_page_stage(
    page: dict,
    stage: str,
    operation,
):
    """
    Execute an individual page treatment.

    Failed treatments remain pending.
    """

    register_treatment(
        page,
        stage,
    )

    start_time = perf_counter()

    try:
        result = operation()

        complete_treatment(
            page,
            stage,
        )

        logger.debug(
            "page_enrichment_stage_completed",
            page_number=page["page_number"],
            stage=stage,
            processing_time_ms=round(
                (perf_counter() - start_time) * 1000,
                2,
            ),
        )

        return result

    except Exception as error:

        page["warnings"].append(
            f"{stage} failed: {type(error).__name__}"
        )

        logger.error(
            "page_enrichment_stage_failed",
            page_number=page["page_number"],
            stage=stage,
            error_type=type(error).__name__,
        )

        return None


def run_document_stage(
    stage_name,
    operation,
    performance,
):
    """
    Execute a document-level enrichment stage.

    Document-level failures stop the pipeline.
    """

    start_time = perf_counter()

    logger.info(
        "document_enrichment_stage_started",
        stage=stage_name,
    )

    try:
        result = operation()

    except Exception as error:

        performance[f"{stage_name}_ms"] = round(
            (perf_counter() - start_time) * 1000,
            2,
        )

        logger.error(
            "document_enrichment_stage_failed",
            stage=stage_name,
            error_type=type(error).__name__,
        )

        raise

    elapsed_ms = round(
        (perf_counter() - start_time) * 1000,
        2,
    )

    performance[f"{stage_name}_ms"] = elapsed_ms

    logger.info(
        "document_enrichment_stage_completed",
        stage=stage_name,
        processing_time_ms=elapsed_ms,
    )

    return result

def enrich_page_content(
    document,
    pdf_page,
    page_result,
    asset_directory,
):

    """
    Execute page-level extraction, selective OCR
    and visual layout reconstruction.
    """

    content = page_result["content"]

    treatments = page_result[
        "recommended_treatments"
    ]

    page_type = page_result["page_type"]

    # ==============================================
    # 1. NATIVE TABLE EXTRACTION
    # ==============================================

    if "table_extraction" in treatments:

        content["tables"] = run_page_stage(
            page_result,
            "table_extraction",
            lambda: extract_native_tables(
                pdf_page
            ),
        )

    # ==============================================
    # 2. SCANNED TABLE EXTRACTION
    # ==============================================

    elif page_type == "likely_scanned":

        content["tables"] = run_page_stage(
            page_result,
            "scanned_table_detection",
            lambda: extract_scanned_tables(
                pdf_page,
                content.get("ocr_text") or {},
            ),
        )

    # ==============================================
    # 3. IMAGE REGION ANALYSIS
    # ==============================================

    if (
        "image_region_analysis" in treatments
        or "visual_content_analysis" in treatments
    ) and page_type != "likely_scanned":

        content["images"] = run_page_stage(
            page_result,
            "image_region_analysis",
            lambda: extract_page_images(
                document,
                pdf_page,
                asset_directory,
            ),
        )

    # ==============================================
    # 4. SELECTIVE OCR
    # ==============================================

    selective_treatment = None

    if "selective_ocr_if_needed" in treatments:

        selective_treatment = (
            "selective_ocr_if_needed"
        )

    elif "ocr_if_text_detected" in treatments:

        selective_treatment = (
            "ocr_if_text_detected"
        )

    if selective_treatment:

        selective_result = run_page_stage(
            page_result,
            selective_treatment,
            lambda: extract_selective_ocr(
                pdf_page,
                page_result,
            ),
        )

        if selective_result is not None:

            content["ocr_text"] = (
                selective_result
            )

            page_result["warnings"].extend(
                selective_result.get(
                    "warnings", []
                )
            )

            confidence = selective_result[
                "ocr_metadata"
            ]["average_confidence"]

            quality_status = selective_result[
                "ocr_metadata"
            ]["quality_status"]

            page_result["ocr_quality"] = {
                "engine": "selective_ocr",
                "quality_status": quality_status,
                "average_confidence": confidence
            }

    # ==============================================
    # 5. VECTOR GRAPHICS ANALYSIS
    # ==============================================

    if "vector_graphics_analysis" in treatments:

        content["graphics"] = run_page_stage(
            page_result,
            "vector_graphics_analysis",
            lambda: extract_vector_graphics(
                pdf_page
            ),
        )

    # ==============================================
    # 6. VISUAL CONTENT ANALYSIS
    # ==============================================

    if "visual_content_analysis" in treatments:

        # Semantic understanding of non-text visual
        # content is not currently implemented.
        #
        # Record this limitation explicitly rather
        # than falsely marking the treatment complete.

        skip_treatment(
            page_result,
            "visual_content_analysis",
            "semantic_visual_analysis_not_supported"
        )

        page_result["warnings"].append(
            "Non-text visual content was not "
            "semantically interpreted"
        )

    # ==============================================
    # 7. VISUAL LAYOUT RECONSTRUCTION
    # ==============================================

    content["visual_layout"] = run_page_stage(
        page_result,
        "visual_layout_analysis",
        lambda: reconstruct_visual_layout(
            page_result
        ),
    )

    # ==============================================
    # 8. UPDATE PAGE STATUS
    # ==============================================

    update_page_status(
        page_result
    )

def process_document_pages(
    pdf_path,
    pages,
    asset_directory,
):
    """
    Perform page-level enrichment using one
    shared PDF document handle.
    """

    with pymupdf.open(pdf_path) as document:

        for page_result in pages:

            if page_result["status"] == "skipped":
                continue

            page_number = page_result[
                "page_number"
            ]

            pdf_page = document.load_page(
                page_number - 1
            )

            enrich_page_content(
                document=document,
                pdf_page=pdf_page,
                page_result=page_result,
                asset_directory=asset_directory,
            )


def reconstruct_structure(pages):
    """
    Reconstruct document hierarchy and mark
    structure treatments as completed.
    """

    structure = reconstruct_document_structure(
        pages
    )

    for page in pages:

        if page["status"] == "skipped":
            continue

        complete_treatment(
            page,
            "structure_reconstruction",
        )

    return structure


def process_document_languages(pages):
    """
    Perform language detection after document
    normalization, structure reconstruction
    and cleaning.
    """

    settings = get_settings()

    if not settings.language_detection_enabled:

        for page in pages:

            if page["status"] == "skipped":
                continue

            skip_treatment(
                page,
                "language_detection",
                "disabled_by_configuration",
            )

        return {
            "enabled": False,
            "primary_language": None,
            "languages": {},
            "page_language_distribution": {},
            "is_multilingual": None,
        }

    for page in pages:

        if page["status"] == "skipped":
            continue

        page["language_analysis"] = run_page_stage(
            page,
            "language_detection",
            lambda: detect_page_languages(page),
        )

    # Avoid passing failed language results
    # into the document-level aggregator.

    language_pages = [
        page
        for page in pages
        if isinstance(
            page.get("language_analysis"),
            dict,
        )
    ]

    if language_pages:

        language_analysis = (
            detect_document_languages(
                language_pages
            )
        )

    else:

        language_analysis = {
            "primary_language": None,
            "languages": {},
            "page_language_distribution": {},
            "is_multilingual": None,
        }

    language_analysis["enabled"] = True

    language_analysis["analyzed_pages"] = len(
        language_pages
    )

    language_analysis["unanalyzed_nonblank_pages"] = (
        sum(
            page["status"] != "skipped"
            for page in pages
        )
        - len(language_pages)
    )

    return language_analysis


def build_enrichment_summary(
    pages,
    structure,
    normalization_summary,
    cleaning_summary,
    language_analysis,
    performance,
):
    """
    Aggregate document enrichment statistics.
    """

    status_counts = Counter(
        page["status"]
        for page in pages
    )

    pending_counts = Counter(
        treatment
        for page in pages
        for treatment in page["pending_treatments"]
    )

    skipped_counts = Counter(
        record["treatment"]
        for page in pages
        for record in page.get(
            "skipped_treatments",
            [],
        )
    )

    tables = [
        table
        for page in pages
        for table in (
            page["content"].get("tables") or []
        )
    ]

    incomplete_pages = [
        {
            "page_number": page["page_number"],
            "status": page["status"],
            "pending_treatments": list(
                page["pending_treatments"]
            ),
        }
        for page in pages
        if (
            page["status"] != "skipped"
            and page["pending_treatments"]
        )
    ]

    return {
        "enrichment_version": ENRICHMENT_VERSION,

        "total_pages": len(pages),

        "total_tables": len(tables),

        "native_tables": sum(
            table.get("extraction_method")
            == "native"
            for table in tables
        ),

        "scanned_tables": sum(
            table.get("extraction_method")
            == "scanned_grid"
            for table in tables
        ),

        "total_images": sum(
            len(
                page["content"].get("images")
                or []
            )
            for page in pages
        ),

        "total_graphics": sum(
            len(
                page["content"].get("graphics")
                or []
            )
            for page in pages
        ),

        "total_sections": structure[
            "section_count"
        ],

        "normalization": normalization_summary,

        "cleaning": cleaning_summary,

        "language_analysis": language_analysis,

        "page_status_distribution": dict(
            status_counts
        ),

        "pending_treatments": dict(
            pending_counts
        ),

        "skipped_treatments": dict(
            skipped_counts
        ),

        "incomplete_page_count": len(
            incomplete_pages
        ),

        "incomplete_pages": incomplete_pages,

        "processing_status": (
            "partially_processed"
            if incomplete_pages
            else "completed"
        ),

        "performance": performance,
    }


def enrich_document(
    pdf_path: str | Path,
    ingestion_result: dict,
    asset_directory: str | Path,
) -> dict:
    """
    Main entry point for document enrichment V2.

    Execution order:

    1. Page-level extraction and layout
    2. Document normalization
    3. Structure reconstruction
    4. Document cleaning
    5. Context-aware language detection
    6. Final enrichment summary
    """

    start_time = perf_counter()

    performance = {}

    pages = ingestion_result["pages"]

    document_metadata = ingestion_result[
        "document_metadata"
    ]

    asset_directory = Path(
        asset_directory
    )

    asset_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger.info(
        "document_enrichment_started",
        version=ENRICHMENT_VERSION,
        total_pages=len(pages),
    )

    # ------------------------------------------
    # Stage 1: Page-level enrichment
    # ------------------------------------------

    run_document_stage(
        "page_enrichment",
        lambda: process_document_pages(
            pdf_path,
            pages,
            asset_directory,
        ),
        performance,
    )

    # ------------------------------------------
    # Stage 2: Document normalization
    # ------------------------------------------

    normalization_summary = run_document_stage(
        "document_normalization",
        lambda: normalize_document(pages),
        performance,
    )

    # ------------------------------------------
    # Stage 3: Structure reconstruction V2
    # ------------------------------------------

    structure = run_document_stage(
        "structure_reconstruction",
        lambda: reconstruct_structure(pages),
        performance,
    )

    # ------------------------------------------
    # Stage 4: Document cleaning V2
    # ------------------------------------------

    cleaning_summary = run_document_stage(
        "document_cleaning",
        lambda: clean_document(pages),
        performance,
    )

    # ------------------------------------------
    # Stage 5: Language detection V2
    # ------------------------------------------

    language_analysis = run_document_stage(
        "language_detection",
        lambda: process_document_languages(
            pages
        ),
        performance,
    )

    document_metadata["language_analysis"] = (
        language_analysis
    )

    # ------------------------------------------
    # Stage 6: Final page status
    # ------------------------------------------

    for page in pages:
        update_page_status(page)

    # ------------------------------------------
    # Stage 7: Build enrichment summary
    # ------------------------------------------

    enrichment_summary = run_document_stage(
        "summary_construction",
        lambda: build_enrichment_summary(
            pages=pages,
            structure=structure,
            normalization_summary=(
                normalization_summary
            ),
            cleaning_summary=cleaning_summary,
            language_analysis=language_analysis,
            performance=performance,
        ),
        performance,
    )

    elapsed_ms = round(
        (perf_counter() - start_time) * 1000,
        2,
    )

    performance["total_processing_time_ms"] = (
        elapsed_ms
    )

    enrichment_summary["processing_time_ms"] = (
        elapsed_ms
    )

    ingestion_result["document_structure"] = (
        structure
    )

    ingestion_result.setdefault(
        "processing_summary",
        {},
    )["document_enrichment"] = enrichment_summary

    logger.info(
        "document_enrichment_finished",

        version=ENRICHMENT_VERSION,

        total_pages=len(pages),

        total_tables=enrichment_summary[
            "total_tables"
        ],

        total_sections=structure[
            "section_count"
        ],

        incomplete_pages=enrichment_summary[
            "incomplete_page_count"
        ],

        processing_status=enrichment_summary[
            "processing_status"
        ],

        processing_time_ms=elapsed_ms,
    )

    return ingestion_result
