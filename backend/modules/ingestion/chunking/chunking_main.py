
import json

from collections import Counter
from copy import deepcopy
from statistics import mean, median
from time import perf_counter

import structlog

from core.config import get_settings

from modules.ingestion.chunking.structure_segmenter import (
    segment_document_structure,
)

from modules.ingestion.chunking.semantic_segmenter import (
    segment_semantically,
)

from modules.ingestion.chunking.chunk_optimizer import (
    optimize_chunks,
)

from modules.ingestion.chunking.chunk_builder import (
    build_chunks,
)

from modules.ingestion.chunking.chunk_validator import (
    validate_chunks,
)


logger = structlog.get_logger(__name__)

CHUNKING_VERSION = "sasc-v2.0"

CHUNKING_STRATEGY = "structure_aware_semantic"


class ChunkingPipelineError(RuntimeError):
    """Raised when a chunking pipeline stage fails."""

    def __init__(self, stage, message):
        self.stage = stage

        super().__init__(
            f"Chunking stage '{stage}' failed: {message}"
        )


def validate_input_document(document):
    """
    Validate the enriched document before starting
    the chunking pipeline.
    """

    if not isinstance(document, dict):
        raise TypeError(
            "Enriched document must be a dictionary."
        )

    required_fields = (
        "document_metadata",
        "pages",
    )

    for field in required_fields:
        if field not in document:
            raise ValueError(
                f"Missing required document field: {field}"
            )

    metadata = document["document_metadata"]

    if not isinstance(metadata, dict):
        raise TypeError(
            "Document metadata must be a dictionary."
        )

    checksum = metadata.get("checksum_sha256")

    if (
        not isinstance(checksum, str)
        or len(checksum) != 64
        or any(
            character not in "0123456789abcdefABCDEF"
            for character in checksum
        )
    ):
        raise ValueError(
            "Document SHA256 checksum is invalid."
        )

    pages = document["pages"]

    if not isinstance(pages, list) or not pages:
        raise ValueError(
            "Document contains no processed pages."
        )

    page_numbers = []

    for page in pages:
        if not isinstance(page, dict):
            raise TypeError(
                "Each document page must be a dictionary."
            )

        page_number = page.get("page_number")

        if (
            type(page_number) is not int
            or page_number < 1
        ):
            raise ValueError(
                "Invalid document page number."
            )

        if not isinstance(page.get("content"), dict):
            raise ValueError(
                f"Page {page_number} has no content dictionary."
            )

        page_numbers.append(page_number)

    if len(page_numbers) != len(set(page_numbers)):
        raise ValueError(
            "Duplicate document page numbers detected."
        )

    expected_pages = metadata.get("total_pages")

    if expected_pages is not None:
        if (
            type(expected_pages) is not int
            or expected_pages < 1
        ):
            raise ValueError(
                "Document page count is invalid."
            )

        if sorted(page_numbers) != list(
            range(1, expected_pages + 1)
        ):
            raise ValueError(
                "Processed pages do not match "
                "the document page count."
            )

    return {
        "document_checksum": checksum,
        "total_pages": len(pages),
        "file_name": metadata.get("file_name"),
        "file_type": metadata.get("file_type"),
    }


def run_stage(
    stage_name,
    stage_function,
    performance,
    *args,
    **kwargs,
):
    """
    Execute a pipeline stage, record its duration
    and handle failures consistently.
    """

    start_time = perf_counter()

    logger.info(
        "chunking_stage_started",
        stage=stage_name,
        version=CHUNKING_VERSION,
    )

    try:
        result = stage_function(
            *args,
            **kwargs,
        )

    except Exception as exception:
        elapsed_ms = round(
            (perf_counter() - start_time) * 1000,
            2,
        )

        performance[
            f"{stage_name}_ms"
        ] = elapsed_ms

        logger.error(
            "chunking_stage_failed",
            stage=stage_name,
            error_type=type(exception).__name__,
            processing_time_ms=elapsed_ms,
        )

        raise ChunkingPipelineError(
            stage_name,
            type(exception).__name__,
        ) from exception

    elapsed_ms = round(
        (perf_counter() - start_time) * 1000,
        2,
    )

    performance[
        f"{stage_name}_ms"
    ] = elapsed_ms

    logger.info(
        "chunking_stage_completed",
        stage=stage_name,
        processing_time_ms=elapsed_ms,
    )

    return result


def validate_stage_output(
    result,
    stage_name,
):
    """
    Ensure a processing stage returned a non-empty
    list of results.
    """

    if not isinstance(result, list):
        raise ChunkingPipelineError(
            stage_name,
            "Expected a list of results.",
        )

    if not result:
        raise ChunkingPipelineError(
            stage_name,
            "Stage returned no results.",
        )


def count_segment_units(segments):
    """
    Count source units contained in a collection
    of structural or semantic segments.
    """

    return sum(
        len(segment.get("units", []))
        for segment in segments
    )


def build_segment_distribution(
    segments,
    field,
):
    """
    Build a distribution for a segment property.
    """

    return dict(
        Counter(
            segment.get(field) or "unknown"
            for segment in segments
        )
    )


def build_chunk_distribution(
    chunks,
    field,
):
    """
    Build a distribution for a chunk metadata field.
    """

    return dict(
        Counter(
            chunk["metadata"].get(field) or "unknown"
            for chunk in chunks
        )
    )


def build_quality_warning_distribution(chunks):
    """
    Aggregate extraction quality warnings without
    modifying individual chunk metadata.
    """

    distribution = Counter()

    for chunk in chunks:
        metadata = chunk["metadata"]

        for warning in metadata.get(
            "quality_warnings",
            [],
        ):
            warning_type = warning.get(
                "type",
                "unknown",
            )

            distribution[warning_type] += 1

    return dict(distribution)


def calculate_chunk_statistics(chunks):
    """
    Calculate final chunk size, token usage,
    page coverage and source reference statistics.
    """

    settings = get_settings()

    token_counts = []

    embedding_token_counts = []

    character_counts = []

    word_counts = []

    represented_pages = set()

    source_reference_count = 0

    cross_page_chunks = 0

    for chunk in chunks:
        metadata = chunk["metadata"]

        token_counts.append(
            metadata["token_count"]
        )

        embedding_token_counts.append(
            metadata["embedding_token_count"]
        )

        character_counts.append(
            metadata["character_count"]
        )

        word_counts.append(
            metadata["word_count"]
        )

        represented_pages.update(
            metadata.get("page_numbers", [])
        )

        source_reference_count += len(
            metadata.get("source_references", [])
        )

        if metadata.get("is_cross_page"):
            cross_page_chunks += 1

    total_chunks = len(chunks)

    small_chunks = sum(
        token_count < settings.chunk_min_tokens
        for token_count in embedding_token_counts
    )

    oversized_chunks = sum(
        token_count > settings.chunk_max_tokens
        for token_count in embedding_token_counts
    )

    return {
        "total_chunks": total_chunks,

        "total_tokens": sum(token_counts),

        "total_embedding_tokens": sum(
            embedding_token_counts
        ),

        "total_characters": sum(
            character_counts
        ),

        "total_words": sum(word_counts),

        "minimum_chunk_tokens": min(
            token_counts,
            default=0,
        ),

        "maximum_chunk_tokens": max(
            token_counts,
            default=0,
        ),

        "average_chunk_tokens": round(
            mean(token_counts),
            2,
        ) if token_counts else 0,

        "median_chunk_tokens": median(
            token_counts
        ) if token_counts else 0,

        "minimum_embedding_tokens": min(
            embedding_token_counts,
            default=0,
        ),

        "maximum_embedding_tokens": max(
            embedding_token_counts,
            default=0,
        ),

        "average_embedding_tokens": round(
            mean(embedding_token_counts),
            2,
        ) if embedding_token_counts else 0,

        "small_chunks": small_chunks,

        "small_chunk_percentage": round(
            small_chunks / total_chunks * 100,
            2,
        ) if total_chunks else 0,

        "oversized_chunks": oversized_chunks,

        "cross_page_chunks": cross_page_chunks,

        "represented_page_count": len(
            represented_pages
        ),

        "represented_pages": sorted(
            represented_pages
        ),

        "total_source_references": (
            source_reference_count
        ),
    }


def build_chunking_summary(
    structural_segments,
    semantic_segments,
    optimized_chunks,
    chunks,
    validation_result,
    performance,
):
    """
    Build the complete chunking processing summary.
    """

    settings = get_settings()

    chunk_statistics = calculate_chunk_statistics(
        chunks
    )

    return {
        "chunking_version": CHUNKING_VERSION,

        "chunking_strategy": CHUNKING_STRATEGY,

        "embedding_model": settings.embedding_model,

        "embedding_dimensions": (
            settings.embedding_dimensions
        ),

        "configuration": {
            "minimum_tokens": (
                settings.chunk_min_tokens
            ),

            "target_tokens": (
                settings.chunk_target_tokens
            ),

            "maximum_tokens": (
                settings.chunk_max_tokens
            ),

            "semantic_threshold": (
                settings.chunk_semantic_threshold
            ),
        },

        "total_structural_segments": len(
            structural_segments
        ),

        "total_structural_source_units": (
            count_segment_units(
                structural_segments
            )
        ),

        "total_semantic_segments": len(
            semantic_segments
        ),

        "total_atomic_units": (
            count_segment_units(
                semantic_segments
            )
        ),

        "total_optimized_chunks": len(
            optimized_chunks
        ),

        **chunk_statistics,

        "structural_context_distribution": (
            build_segment_distribution(
                structural_segments,
                "context_type",
            )
        ),

        "structural_segment_distribution": (
            build_segment_distribution(
                structural_segments,
                "segment_type",
            )
        ),

        "semantic_boundary_distribution": (
            build_segment_distribution(
                semantic_segments,
                "boundary_reason",
            )
        ),

        "optimization_distribution": (
            build_chunk_distribution(
                chunks,
                "optimization_reason",
            )
        ),

        "content_type_distribution": (
            build_chunk_distribution(
                chunks,
                "content_type",
            )
        ),

        "language_distribution": (
            build_chunk_distribution(
                chunks,
                "language",
            )
        ),

        "extraction_method_distribution": (
            build_chunk_distribution(
                chunks,
                "extraction_method",
            )
        ),

        "quality_distribution": (
            build_chunk_distribution(
                chunks,
                "quality_status",
            )
        ),

        "quality_warning_distribution": (
            build_quality_warning_distribution(
                chunks
            )
        ),

        "validation": validation_result,

        "performance": performance,
    }


def determine_document_quality(
    chunks,
    validation_result,
):
    """
    Determine overall quality status separately
    from structural processing status.
    """

    if not validation_result["is_valid"]:
        return "failed"

    if any(
        chunk["metadata"].get("quality_status")
        == "needs_review"
        for chunk in chunks
    ):
        return "needs_review"

    return "unverified"


def build_final_result(
    enriched_document,
    chunks,
    chunking_summary,
    validation_result,
):
    """
    Construct the final ingestion output.

    Intermediate pages, structural segments,
    semantic segments and embedding vectors
    are not included.
    """

    processing_summary = deepcopy(
        enriched_document.get(
            "processing_summary",
            {},
        )
    )

    processing_summary["chunking"] = (
        chunking_summary
    )

    processing_summary["processing_status"] = (
        "completed"
    )

    processing_summary["quality_status"] = (
        determine_document_quality(
            chunks,
            validation_result,
        )
    )

    return {
        "document_metadata": deepcopy(
            enriched_document[
                "document_metadata"
            ]
        ),

        "document_structure": deepcopy(
            enriched_document.get(
                "document_structure",
                {},
            )
        ),

        "chunks": chunks,

        "processing_summary": (
            processing_summary
        ),
    }


def start_chunking(enriched_document):
    """
    Main entry point for Structure-Aware
    Semantic Chunking V2.

    Pipeline:

    1. Input validation
    2. Structure segmentation
    3. Semantic segmentation
    4. Chunk optimization
    5. Chunk construction
    6. Independent validation
    7. Final result construction

    Parameters
    ----------
    enriched_document : dict
        Document returned by the enrichment pipeline.

    Returns
    -------
    dict
        JSON-compatible document containing meaningful
        chunks, metadata and processing statistics.
    """

    pipeline_start = perf_counter()

    performance = {}

    # ------------------------------------------
    # Stage 0: Input validation
    # ------------------------------------------

    input_summary = run_stage(
        "input_validation",
        validate_input_document,
        performance,
        enriched_document,
    )

    logger.info(
        "chunking_pipeline_started",
        version=CHUNKING_VERSION,
        strategy=CHUNKING_STRATEGY,
        total_pages=input_summary["total_pages"],
    )

    # ------------------------------------------
    # Stage 1: Structure segmentation
    # ------------------------------------------

    structural_segments = run_stage(
        "structure_segmentation",
        segment_document_structure,
        performance,
        enriched_document,
    )

    validate_stage_output(
        structural_segments,
        "structure_segmentation",
    )

    # ------------------------------------------
    # Stage 2: Semantic segmentation
    # ------------------------------------------

    semantic_segments = run_stage(
        "semantic_segmentation",
        segment_semantically,
        performance,
        structural_segments,
    )

    validate_stage_output(
        semantic_segments,
        "semantic_segmentation",
    )

    # ------------------------------------------
    # Stage 3: Chunk optimization
    # ------------------------------------------

    optimized_chunks = run_stage(
        "chunk_optimization",
        optimize_chunks,
        performance,
        semantic_segments,
    )

    validate_stage_output(
        optimized_chunks,
        "chunk_optimization",
    )

    # ------------------------------------------
    # Stage 4: Chunk construction
    # ------------------------------------------

    chunks = run_stage(
        "chunk_construction",
        build_chunks,
        performance,
        optimized_chunks,
        enriched_document,
    )

    validate_stage_output(
        chunks,
        "chunk_construction",
    )

    # ------------------------------------------
    # Stage 5: Independent validation
    # ------------------------------------------

    validation_result = run_stage(
        "chunk_validation",
        validate_chunks,
        performance,
        chunks=chunks,
        structural_segments=structural_segments,
        semantic_segments=semantic_segments,
        document=enriched_document,
    )

    if not validation_result["is_valid"]:
        logger.error(
            "chunking_pipeline_validation_failed",

            total_errors=validation_result[
                "total_errors"
            ],

            error_distribution=validation_result[
                "error_distribution"
            ],
        )

        raise ChunkingPipelineError(
            "chunk_validation",
            (
                "Independent validation detected "
                f"{validation_result['total_errors']} errors."
            ),
        )

    # ------------------------------------------
    # Stage 6: Build processing summary
    # ------------------------------------------

    chunking_summary = run_stage(
        "summary_construction",
        build_chunking_summary,
        performance,
        structural_segments,
        semantic_segments,
        optimized_chunks,
        chunks,
        validation_result,
        performance,
    )

    # ------------------------------------------
    # Stage 7: Build final result
    # ------------------------------------------

    final_result = run_stage(
        "result_construction",
        build_final_result,
        performance,
        enriched_document,
        chunks,
        chunking_summary,
        validation_result,
    )

    # ------------------------------------------
    # Stage 8: Verify JSON compatibility
    # ------------------------------------------

    run_stage(
        "json_validation",
        json.dumps,
        performance,
        final_result,
        ensure_ascii=False,
        allow_nan=False,
    )

    performance["total_processing_time_ms"] = round(
        (perf_counter() - pipeline_start) * 1000,
        2,
    )

    logger.info(
        "chunking_pipeline_completed",

        version=CHUNKING_VERSION,

        total_structural_segments=len(
            structural_segments
        ),

        total_semantic_segments=len(
            semantic_segments
        ),

        total_chunks=len(chunks),

        total_errors=validation_result[
            "total_errors"
        ],

        total_warnings=validation_result[
            "total_warnings"
        ],

        document_coverage_percentage=(
            validation_result[
                "document_coverage"
            ]["coverage_percentage"]
        ),

        quality_status=final_result[
            "processing_summary"
        ]["quality_status"],

        total_processing_time_ms=performance[
            "total_processing_time_ms"
        ],
    )

    return final_result
