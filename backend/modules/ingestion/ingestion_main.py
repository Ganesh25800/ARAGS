import argparse
import json

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import structlog

from core.config import get_settings
from core.logger import configure_logging

from modules.ingestion.pdf_analyzer import (
    analyze_pdf,
)

from modules.ingestion.ingestion_processor import (
    start_ingestion,
)

from modules.ingestion.document_enrichment import (
    enrich_document,
)

from modules.ingestion.chunking.chunking_main import (
    start_chunking,
)

from infrastructure.models.embedding_service import (
    close_embedding_client,
)


logger = structlog.get_logger(__name__)

INGESTION_VERSION = "2.0"


# ==================================================
# INGESTION PIPELINE ERROR
# ==================================================

class IngestionPipelineError(RuntimeError):
    """
    Raised when an ingestion pipeline stage fails.
    """

    def __init__(
        self,
        stage,
        message,
    ):

        self.stage = stage

        super().__init__(
            f"Ingestion stage '{stage}' failed: {message}"
        )


# ==================================================
# INPUT FILE VALIDATION
# ==================================================

def validate_input_file(
    file_path: str | Path,
) -> Path:
    """
    Validate the input file before processing.

    User-specific quotas are handled outside
    the ingestion subsystem.
    """

    settings = get_settings()

    path = Path(
        file_path
    ).expanduser().resolve()

    if not path.exists():

        raise FileNotFoundError(
            f"Input file does not exist: {path}"
        )

    if not path.is_file():

        raise ValueError(
            "Input path must point to a file."
        )

    file_type = path.suffix.lower().lstrip(".")

    if file_type not in settings.supported_file_types:

        raise ValueError(
            f"Unsupported file type: {file_type}"
        )

    if file_type != "pdf":

        raise NotImplementedError(
            f"{file_type.upper()} ingestion "
            "is not implemented yet."
        )

    file_size = path.stat().st_size

    if file_size <= 0:

        raise ValueError(
            "Input file is empty."
        )

    maximum_file_size = max(
        settings.guest_max_file_size_mb,
        settings.registered_max_file_size_mb,
    ) * 1024 * 1024

    if file_size > maximum_file_size:

        raise ValueError(
            "Input file exceeds the configured "
            "ingestion file-size limit."
        )

    return path


# ==================================================
# ANALYZED DOCUMENT VALIDATION
# ==================================================

def validate_analyzed_document(
    analyzed_result: dict,
):
    """
    Validate document analysis before extraction.
    """

    settings = get_settings()

    if not isinstance(analyzed_result, dict):

        raise TypeError(
            "PDF analyzer returned an invalid result."
        )

    if "document_metadata" not in analyzed_result:

        raise ValueError(
            "Document metadata is missing."
        )

    pages = analyzed_result.get("pages")

    if not isinstance(pages, list) or not pages:

        raise ValueError(
            "PDF contains no analyzable pages."
        )

    if len(pages) > settings.max_pdf_pages:

        raise ValueError(
            f"PDF exceeds the maximum allowed "
            f"page count of {settings.max_pdf_pages}."
        )

    metadata = analyzed_result[
        "document_metadata"
    ]

    checksum = metadata.get(
        "checksum_sha256"
    )

    if (
        not isinstance(checksum, str)
        or len(checksum) != 64
        or any(
            character not in "0123456789abcdefABCDEF"
            for character in checksum
        )
    ):

        raise ValueError(
            "Invalid document checksum."
        )

    expected_page_numbers = list(
        range(1, len(pages) + 1)
    )

    actual_page_numbers = [
        page["page_number"]
        for page in pages
    ]

    if actual_page_numbers != expected_page_numbers:

        raise ValueError(
            "Analyzed document page ordering is invalid."
        )


# ==================================================
# PIPELINE STAGE EXECUTOR
# ==================================================

def run_ingestion_stage(
    stage_name,
    operation,
    performance,
    *args,
    **kwargs,
):
    """
    Execute a pipeline stage with consistent
    logging, timing and error handling.
    """

    start_time = perf_counter()

    logger.info(
        "ingestion_stage_started",
        stage=stage_name,
        version=INGESTION_VERSION,
    )

    try:

        result = operation(
            *args,
            **kwargs,
        )

    except Exception as error:

        elapsed_ms = round(
            (perf_counter() - start_time) * 1000,
            2,
        )

        performance[f"{stage_name}_ms"] = (
            elapsed_ms
        )

        logger.error(
            "ingestion_stage_failed",
            stage=stage_name,
            error_type=type(error).__name__,
            processing_time_ms=elapsed_ms,
        )

        raise IngestionPipelineError(
            stage_name,
            type(error).__name__,
        ) from error

    elapsed_ms = round(
        (perf_counter() - start_time) * 1000,
        2,
    )

    performance[f"{stage_name}_ms"] = (
        elapsed_ms
    )

    logger.info(
        "ingestion_stage_completed",
        stage=stage_name,
        processing_time_ms=elapsed_ms,
    )

    return result


# ==================================================
# ENRICHED DOCUMENT VALIDATION
# ==================================================

def validate_enriched_document(
    enriched_document: dict,
):
    """
    Ensure mandatory document treatments have
    completed before creating final chunks.

    Extraction quality warnings are permitted,
    but incomplete processing is not silently
    accepted.
    """

    enrichment_summary = enriched_document[
        "processing_summary"
    ]["document_enrichment"]

    incomplete_pages = enrichment_summary.get(
        "incomplete_pages",
        [],
    )

    if incomplete_pages:

        logger.error(
            "incomplete_document_enrichment",

            incomplete_page_count=len(
                incomplete_pages
            ),

            pending_treatments=enrichment_summary.get(
                "pending_treatments",
                {},
            ),
        )

        raise ValueError(
            f"{len(incomplete_pages)} pages "
            "contain unfinished treatments."
        )

    cleaning_validation = enrichment_summary[
        "cleaning"
    ]["validation"]

    if not cleaning_validation["is_valid"]:

        raise ValueError(
            "Document cleaning validation failed."
        )


# ==================================================
# FINAL RESULT VALIDATION
# ==================================================

def validate_final_result(
    final_result: dict,
):
    """
    Verify the final public ingestion output.
    """

    expected_fields = {
        "document_metadata",
        "document_structure",
        "chunks",
        "processing_summary",
    }

    if set(final_result) != expected_fields:

        raise ValueError(
            "Unexpected final ingestion output structure."
        )

    chunks = final_result["chunks"]

    if not isinstance(chunks, list) or not chunks:

        raise ValueError(
            "Ingestion produced no meaningful chunks."
        )

    summary = final_result[
        "processing_summary"
    ]

    chunking_summary = summary["chunking"]

    validation = chunking_summary["validation"]

    if not validation["is_valid"]:

        raise ValueError(
            "Final chunk validation failed."
        )

    if validation["total_errors"] != 0:

        raise ValueError(
            "Final chunks contain validation errors."
        )

    if validation["missing_source_units"] != 0:

        raise ValueError(
            "Source units were lost during ingestion."
        )

    if validation["unexpected_source_units"] != 0:

        raise ValueError(
            "Unexpected source units were introduced."
        )

    if validation["document_coverage"][
        "coverage_percentage"
    ] != 100.0:

        raise ValueError(
            "Retained document source coverage is incomplete."
        )

    for chunk in chunks:

        metadata = chunk["metadata"]

        if not chunk.get("text", "").strip():

            raise ValueError(
                "Final output contains an empty chunk."
            )

        if not metadata.get("source_references"):

            raise ValueError(
                "Final chunk is missing source references."
            )

        for forbidden_field in (
            "embedding",
            "embeddings",
            "vector",
            "vectors",
        ):

            if (
                forbidden_field in chunk
                or forbidden_field in metadata
            ):

                raise ValueError(
                    "Final ingestion output must not "
                    "contain embedding vectors."
                )

    # Reject values that cannot be serialized
    # into valid JSON.

    json.dumps(
        final_result,
        ensure_ascii=False,
        allow_nan=False,
    )


# ==================================================
# INTERNAL INGESTION PIPELINE
# ==================================================

def _run_ingestion_pipeline(
    file_path: str | Path,
    asset_directory: Path,
) -> dict:
    """
    Execute the complete document ingestion pipeline.

    All extracted assets are stored in the temporary
    asset directory supplied by the public entry point.

    Returns:
        - document_metadata
        - document_structure
        - chunks
        - processing_summary
    """

    pipeline_start = perf_counter()

    performance = {}

    # ----------------------------------------------
    # Stage 0: Input validation
    # ----------------------------------------------

    path = run_ingestion_stage(
        "input_validation",
        validate_input_file,
        performance,
        file_path,
    )

    logger.info(
        "ingestion_pipeline_started",

        version=INGESTION_VERSION,

        file_type=path.suffix.lower().lstrip("."),

        file_size_bytes=path.stat().st_size,
    )

    # ----------------------------------------------
    # Stage 1: PDF analysis
    # ----------------------------------------------

    analyzed_result = run_ingestion_stage(
        "pdf_analysis",
        analyze_pdf,
        performance,
        path,
    )

    run_ingestion_stage(
        "analysis_validation",
        validate_analyzed_document,
        performance,
        analyzed_result,
    )

    # ----------------------------------------------
    # Stage 2: Document extraction
    # ----------------------------------------------

    extracted_document = run_ingestion_stage(
        "document_extraction",
        start_ingestion,
        performance,
        path,
        analyzed_result,
    )

    # The analyzer result is no longer required.

    del analyzed_result

    # ----------------------------------------------
    # Stage 3: Document enrichment
    # ----------------------------------------------

    enriched_document = run_ingestion_stage(
        "document_enrichment",
        enrich_document,
        performance,
        path,
        extracted_document,
        asset_directory,
    )

    run_ingestion_stage(
        "enrichment_validation",
        validate_enriched_document,
        performance,
        enriched_document,
    )

    # ----------------------------------------------
    # Stage 4: Structure-aware semantic chunking
    # ----------------------------------------------

    final_result = run_ingestion_stage(
        "document_chunking",
        start_chunking,
        performance,
        enriched_document,
    )

    # ----------------------------------------------
    # Stage 5: Final processing summary
    # ----------------------------------------------

    processing_summary = final_result[
        "processing_summary"
    ]

    processing_summary["ingestion"] = {
        "ingestion_version": INGESTION_VERSION,

        "file_type": path.suffix.lower().lstrip("."),

        "file_size_bytes": path.stat().st_size,

        "processing_status": "completed",

        "quality_status": processing_summary[
            "quality_status"
        ],

        "performance": performance,
    }

    # ----------------------------------------------
    # Stage 6: Final output validation
    # ----------------------------------------------

    run_ingestion_stage(
        "final_validation",
        validate_final_result,
        performance,
        final_result,
    )

    performance["total_processing_time_ms"] = round(
        (perf_counter() - pipeline_start) * 1000,
        2,
    )

    processing_summary["processing_status"] = (
        "completed"
    )

    chunking_summary = processing_summary[
        "chunking"
    ]

    logger.info(
        "ingestion_pipeline_completed",

        version=INGESTION_VERSION,

        total_chunks=len(
            final_result["chunks"]
        ),

        total_source_references=chunking_summary[
            "total_source_references"
        ],

        validation_errors=chunking_summary[
            "validation"
        ]["total_errors"],

        validation_warnings=chunking_summary[
            "validation"
        ]["total_warnings"],

        document_coverage_percentage=(
            chunking_summary["validation"][
                "document_coverage"
            ]["coverage_percentage"]
        ),

        quality_status=processing_summary[
            "quality_status"
        ],

        total_processing_time_ms=performance[
            "total_processing_time_ms"
        ],
    )

    return final_result


# ==================================================
# PUBLIC INGESTION ENTRY POINT
# ==================================================

def start_ingestion_pipeline(
    file_path: str | Path,
) -> dict:
    """
    Public entry point for document ingestion.

    Creates an isolated temporary workspace for
    extracted images and intermediate assets.

    The workspace is automatically deleted when
    ingestion completes or raises an exception.

    The original input document remains the
    responsibility of the caller.
    """

    logger.info(
        "temporary_ingestion_workspace_initializing"
    )

    with TemporaryDirectory(
        prefix="arags_ingestion_"
    ) as temporary_directory:

        asset_directory = (
            Path(temporary_directory) / "assets"
        )

        asset_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        logger.info(
            "temporary_ingestion_workspace_created"
        )

        final_result = _run_ingestion_pipeline(
            file_path=file_path,
            asset_directory=asset_directory,
        )

    logger.info(
        "temporary_ingestion_workspace_deleted"
    )

    return final_result


# ==================================================
# LOCAL TESTING ENTRY POINT
# ==================================================

def main_ingestion(
    file_path: str | Path | None = None,
):
    """
    Command-line entry point for local testing.

    When a file path is provided directly, return
    the ingestion result without saving a JSON file.

    When executed from the terminal, optionally
    save the ingestion result to a JSON file.
    """

    configure_logging()

    try:

        if file_path is not None:

            return start_ingestion_pipeline(
                file_path
            )

        parser = argparse.ArgumentParser(
            description=(
                "ARAGS document ingestion pipeline"
            ),
        )

        parser.add_argument(
            "file_path",
            type=Path,
            help="Path to the input document.",
        )

        parser.add_argument(
            "--output",
            type=Path,
            default=None,
            help=(
                "Optional path to save the final "
                "JSON output."
            ),
        )

        arguments = parser.parse_args()

        result = start_ingestion_pipeline(
            arguments.file_path
        )

        if arguments.output is not None:

            output_path = arguments.output.resolve()

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_path.write_text(
                json.dumps(
                    result,
                    indent=4,
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )

            logger.info(
                "ingestion_result_saved"
            )

        return result

    finally:

        close_embedding_client()


if __name__ == "__main__":

    main_ingestion()