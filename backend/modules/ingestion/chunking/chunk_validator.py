
import hashlib
import json
import uuid

from collections import Counter, defaultdict
from math import isfinite
from time import perf_counter

import structlog

from core.config import get_settings

from infrastructure.models.tokenizer_service import (
    count_tokens,
    count_embedding_tokens,
)

from modules.ingestion.chunking.semantic_segmenter import (
    join_units,
)


logger = structlog.get_logger(__name__)

VALIDATION_VERSION = "2.0"


def calculate_content_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def add_error(
    errors,
    error_type,
    message,
    chunk_index=None,
    unit_id=None,
):
    errors.append({
        "error_type": error_type,
        "message": message,
        "chunk_index": chunk_index,
        "unit_id": unit_id,
    })


def add_warning(
    warnings,
    warning_type,
    message,
    chunk_index=None,
):
    warnings.append({
        "warning_type": warning_type,
        "message": message,
        "chunk_index": chunk_index,
    })


def build_unit_lookup(segments):
    lookup = {}

    for segment in segments:
        for unit in segment["units"]:
            unit_id = unit["unit_id"]

            if unit_id in lookup:
                raise ValueError(
                    f"Duplicate source unit: {unit_id}"
                )

            lookup[unit_id] = unit

    return lookup


def get_ordered_unit_ids(segments):
    return [
        unit["unit_id"]
        for segment in segments
        for unit in segment["units"]
    ]


def validate_chunk_identity(
    chunk,
    expected_index,
    document_checksum,
    errors,
):
    chunk_id = chunk.get("chunk_id")

    metadata = chunk.get("metadata", {})

    if chunk.get("chunk_index") != expected_index:
        add_error(
            errors,
            "invalid_chunk_index",
            "Chunk index is not sequential.",
            expected_index,
        )

    try:
        parsed_id = uuid.UUID(chunk_id)

        if parsed_id.version != 5:
            raise ValueError("Expected UUID version 5.")

    except (ValueError, TypeError, AttributeError):
        add_error(
            errors,
            "invalid_chunk_id",
            "Chunk ID is not a valid UUID5.",
            expected_index,
        )

    if metadata.get(
        "document_checksum"
    ) != document_checksum:
        add_error(
            errors,
            "document_checksum_mismatch",
            "Chunk belongs to a different document.",
            expected_index,
        )

    text = chunk.get("text")

    if not isinstance(text, str):
        return

    content_hash = calculate_content_hash(text)

    identity = (
        f"arags:"
        f"{document_checksum}:"
        f"sasc-v2.0:"
        f"{expected_index}:"
        f"{content_hash}"
    )

    expected_id = str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            identity,
        )
    )

    if chunk_id != expected_id:
        add_error(
            errors,
            "deterministic_identity_mismatch",
            "Chunk UUID does not match its content.",
            expected_index,
        )


def validate_chunk_text(
    chunk,
    errors,
    warnings,
):
    settings = get_settings()

    index = chunk.get("chunk_index")

    text = chunk.get("text")

    metadata = chunk.get("metadata", {})

    if (
        not isinstance(text, str)
        or not text.strip()
    ):
        add_error(
            errors,
            "empty_chunk",
            "Chunk contains no meaningful text.",
            index,
        )

        return

    expected_hash = calculate_content_hash(text)

    if metadata.get(
        "content_hash"
    ) != expected_hash:
        add_error(
            errors,
            "content_hash_mismatch",
            "Chunk text hash is incorrect.",
            index,
        )

    expected_statistics = {
        "character_count": len(text),
        "word_count": len(text.split()),
        "token_count": count_tokens(text),
        "embedding_token_count": (
            count_embedding_tokens(text)
        ),
    }

    for field, expected in expected_statistics.items():
        if metadata.get(field) != expected:
            add_error(
                errors,
                "incorrect_text_statistics",
                f"Incorrect value for {field}.",
                index,
            )

    embedding_tokens = expected_statistics[
        "embedding_token_count"
    ]

    if embedding_tokens > settings.chunk_max_tokens:
        add_error(
            errors,
            "oversized_chunk",
            "Chunk exceeds maximum embedding tokens.",
            index,
        )

    is_small = (
        embedding_tokens
        < settings.chunk_min_tokens
    )

    if metadata.get("is_small_chunk") != is_small:
        add_error(
            errors,
            "incorrect_small_chunk_flag",
            "Small chunk classification is incorrect.",
            index,
        )

    if is_small:
        add_warning(
            warnings,
            "small_chunk",
            f"Chunk contains {embedding_tokens} embedding tokens.",
            index,
        )

    if (
        metadata.get("content_type") == "heading"
        and embedding_tokens < 20
    ):
        add_warning(
            warnings,
            "standalone_heading",
            "Heading may require additional context.",
            index,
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
            add_error(
                errors,
                "unexpected_embedding_vector",
                "Final ingestion output must not contain vectors.",
                index,
            )


def build_page_lookup(document):
    return {
        page["page_number"]: page
        for page in document.get("pages", [])
    }


def build_document_source_lookup(document):
    lookup = {}

    for page in document.get("pages", []):
        page_number = page["page_number"]

        content = page.get("content", {})

        for extraction_type in (
            "native_text",
            "ocr_text",
        ):
            extraction = (
                content.get(extraction_type)
                or {}
            )

            for block in extraction.get(
                "content_blocks",
                [],
            ):
                block_id = block["block_id"]

                lookup[
                    (
                        page_number,
                        "text_block",
                        block_id,
                    )
                ] = block

        for table in content.get("tables") or []:
            table_id = table["table_id"]

            lookup[
                (
                    page_number,
                    "table",
                    table_id,
                )
            ] = table

    return lookup


def validate_bounding_box(
    reference,
    errors,
    chunk_index,
):
    bounding_box = reference.get("bounding_box")

    if bounding_box is None:
        return

    if (
        not isinstance(bounding_box, (list, tuple))
        or len(bounding_box) != 4
        or not all(
            isinstance(value, (int, float))
            and isfinite(value)
            for value in bounding_box
        )
    ):
        add_error(
            errors,
            "invalid_bounding_box",
            "Source bounding box is malformed.",
            chunk_index,
            reference.get("unit_id"),
        )

        return

    x0, y0, x1, y1 = bounding_box

    if x0 > x1 or y0 > y1:
        add_error(
            errors,
            "invalid_bounding_box_order",
            "Bounding box coordinates are reversed.",
            chunk_index,
            reference.get("unit_id"),
        )


def validate_document_source(
    reference,
    source_lookup,
    errors,
    chunk_index,
):
    source_type = reference.get("source_type")

    page_number = reference.get("page_number")

    if source_type == "text_block":
        source_id = reference.get("block_id")

    elif source_type == "table":
        source_id = reference.get("table_id")

    else:
        add_error(
            errors,
            "unknown_source_type",
            "Source reference type is unsupported.",
            chunk_index,
            reference.get("unit_id"),
        )

        return

    source_key = (
        page_number,
        source_type,
        source_id,
    )

    if source_key not in source_lookup:
        add_error(
            errors,
            "missing_document_source",
            "Referenced source does not exist in the document.",
            chunk_index,
            reference.get("unit_id"),
        )

    for redundant_reference in reference.get(
        "redundant_text_source_references",
        [],
    ):
        redundant_key = (
            redundant_reference.get("page_number"),
            "text_block",
            redundant_reference.get("block_id"),
        )

        if redundant_key not in source_lookup:
            add_error(
                errors,
                "missing_redundant_source",
                "Deduplicated table source does not exist.",
                chunk_index,
                reference.get("unit_id"),
            )


def validate_chunk_source_references(
    chunk,
    atomic_lookup,
    source_lookup,
    page_lookup,
    errors,
):
    index = chunk.get("chunk_index")

    text = chunk.get("text", "")

    metadata = chunk.get("metadata", {})

    references = metadata.get(
        "source_references",
        [],
    )

    unit_ids = metadata.get(
        "source_unit_ids",
        [],
    )

    if not references:
        add_error(
            errors,
            "missing_source_references",
            "Chunk contains no source references.",
            index,
        )

        return

    if len(references) != len(unit_ids):
        add_error(
            errors,
            "source_reference_count_mismatch",
            "Source unit and reference counts differ.",
            index,
        )

    if metadata.get(
        "source_unit_count"
    ) != len(references):
        add_error(
            errors,
            "incorrect_source_unit_count",
            "Source unit count is incorrect.",
            index,
        )

    reference_ids = [
        reference.get("unit_id")
        for reference in references
    ]

    if reference_ids != unit_ids:
        add_error(
            errors,
            "source_reference_order_mismatch",
            "Source reference order is incorrect.",
            index,
        )

    previous_end = 0

    for reference in references:
        unit_id = reference.get("unit_id")

        unit = atomic_lookup.get(unit_id)

        if unit is None:
            add_error(
                errors,
                "unknown_atomic_unit",
                "Referenced atomic unit does not exist.",
                index,
                unit_id,
            )

            continue

        start = reference.get("chunk_char_start")

        end = reference.get("chunk_char_end")

        if not (
            isinstance(start, int)
            and isinstance(end, int)
            and 0 <= start <= end <= len(text)
        ):
            add_error(
                errors,
                "invalid_chunk_offsets",
                "Chunk character offsets are invalid.",
                index,
                unit_id,
            )

            continue

        if start < previous_end:
            add_error(
                errors,
                "overlapping_chunk_offsets",
                "Source character offsets overlap.",
                index,
                unit_id,
            )

        elif text[previous_end:start] not in {
            "",
            "\n\n",
        }:
            add_error(
                errors,
                "unmapped_chunk_text",
                "Chunk contains unexpected unmapped text.",
                index,
                unit_id,
            )

        if text[start:end] != unit["text"]:
            add_error(
                errors,
                "source_text_mismatch",
                "Chunk passage differs from the atomic unit.",
                index,
                unit_id,
            )

        original_reference = unit[
            "source_reference"
        ]

        for field in (
            "page_number",
            "block_id",
            "table_id",
            "source_type",
            "source_char_start",
            "source_char_end",
            "line_start",
            "line_end",
            "bounding_box",
        ):
            if (
                reference.get(field)
                != original_reference.get(field)
            ):
                add_error(
                    errors,
                    "source_metadata_mismatch",
                    f"Source metadata changed: {field}.",
                    index,
                    unit_id,
                )

        source_start = reference.get(
            "source_char_start"
        )

        source_end = reference.get(
            "source_char_end"
        )

        if not (
            isinstance(source_start, int)
            and isinstance(source_end, int)
            and 0 <= source_start <= source_end
            and source_end - source_start
            == len(unit["text"])
        ):
            add_error(
                errors,
                "invalid_source_offsets",
                "Original source offsets are incorrect.",
                index,
                unit_id,
            )

        page_number = reference.get(
            "page_number"
        )

        if page_number not in page_lookup:
            add_error(
                errors,
                "unknown_page",
                "Referenced page does not exist.",
                index,
                unit_id,
            )

        validate_bounding_box(
            reference,
            errors,
            index,
        )

        validate_document_source(
            reference,
            source_lookup,
            errors,
            index,
        )

        previous_end = end

    if previous_end != len(text):
        add_error(
            errors,
            "incomplete_chunk_coverage",
            "Source references do not cover the complete chunk.",
            index,
        )

    if all(
        unit_id in atomic_lookup
        for unit_id in unit_ids
    ):
        expected_text = join_units([
            atomic_lookup[unit_id]
            for unit_id in unit_ids
        ])

        if text != expected_text:
            add_error(
                errors,
                "chunk_reconstruction_mismatch",
                "Chunk cannot be reconstructed from its units.",
                index,
            )


def validate_page_metadata(
    chunk,
    errors,
):
    index = chunk.get("chunk_index")

    metadata = chunk["metadata"]

    references = metadata.get(
        "source_references",
        [],
    )

    page_numbers = sorted({
        reference["page_number"]
        for reference in references
        if isinstance(
            reference.get("page_number"),
            int,
        )
    })

    if not page_numbers:
        add_error(
            errors,
            "missing_page_metadata",
            "Chunk has no valid source pages.",
            index,
        )

        return

    expected_metadata = {
        "page_numbers": page_numbers,
        "page_start": page_numbers[0],
        "page_end": page_numbers[-1],
        "page_count": len(page_numbers),
        "is_cross_page": len(page_numbers) > 1,
    }

    for field, expected in expected_metadata.items():
        if metadata.get(field) != expected:
            add_error(
                errors,
                "incorrect_page_metadata",
                f"Incorrect page metadata: {field}.",
                index,
            )

    grouped_references = defaultdict(list)

    for reference in references:
        grouped_references[
            reference["page_number"]
        ].append(reference)

    page_references = metadata.get(
        "page_references",
        [],
    )

    actual_pages = [
        reference.get("page_number")
        for reference in page_references
    ]

    if actual_pages != page_numbers:
        add_error(
            errors,
            "page_reference_mismatch",
            "Page reference list is incorrect.",
            index,
        )

    for page_reference in page_references:
        page_number = page_reference[
            "page_number"
        ]

        page_units = grouped_references[
            page_number
        ]

        if page_reference.get(
            "source_unit_count"
        ) != len(page_units):
            add_error(
                errors,
                "page_unit_count_mismatch",
                "Page source unit count is incorrect.",
                index,
            )

        for field, source_field in (
            ("block_ids", "block_id"),
            ("table_ids", "table_id"),
        ):
            expected = {
                reference[source_field]
                for reference in page_units
                if reference.get(source_field)
            }

            actual = set(
                page_reference.get(field, [])
            )

            if actual != expected:
                add_error(
                    errors,
                    "page_source_id_mismatch",
                    f"Incorrect page reference {field}.",
                    index,
                )

        line_starts = [
            reference["line_start"]
            for reference in page_units
            if isinstance(
                reference.get("line_start"),
                int,
            )
        ]

        line_ends = [
            reference["line_end"]
            for reference in page_units
            if isinstance(
                reference.get("line_end"),
                int,
            )
        ]

        expected_start = (
            min(line_starts)
            if line_starts
            else None
        )

        expected_end = (
            max(line_ends)
            if line_ends
            else None
        )

        if (
            page_reference.get("line_start")
            != expected_start
            or page_reference.get("line_end")
            != expected_end
        ):
            add_error(
                errors,
                "page_line_range_mismatch",
                "Page line range is incorrect.",
                index,
            )


def validate_structural_context(
    chunk,
    errors,
):
    index = chunk.get("chunk_index")

    metadata = chunk["metadata"]

    references = metadata.get(
        "source_references",
        [],
    )

    root_sections = {
        reference.get("root_section_id")
        for reference in references
        if reference.get("root_section_id")
    }

    if len(root_sections) > 1:
        add_error(
            errors,
            "incompatible_root_sections",
            "Chunk crosses incompatible root sections.",
            index,
        )

    expected_root = (
        next(iter(root_sections))
        if len(root_sections) == 1
        else None
    )

    if metadata.get(
        "root_section_id"
    ) != expected_root:
        add_error(
            errors,
            "root_section_mismatch",
            "Root section metadata is incorrect.",
            index,
        )

    expected_sections = {
        reference.get("section_id")
        for reference in references
        if reference.get("section_id")
    }

    if set(
        metadata.get("section_ids", [])
    ) != expected_sections:
        add_error(
            errors,
            "section_id_mismatch",
            "Section identifiers are inconsistent.",
            index,
        )

    heading_paths = [
        reference.get("heading_path") or []
        for reference in references
    ]

    common_path = (
        list(heading_paths[0])
        if heading_paths
        else []
    )

    for path in heading_paths[1:]:
        prefix = []

        for left, right in zip(
            common_path,
            path,
        ):
            if left != right:
                break

            prefix.append(left)

        common_path = prefix

    if metadata.get(
        "heading_path"
    ) != common_path:
        add_error(
            errors,
            "heading_path_mismatch",
            "Common heading path is incorrect.",
            index,
        )

    source_types = {
        reference.get("source_type")
        for reference in references
    }

    if (
        metadata.get("segment_type") == "table"
        and source_types != {"table"}
    ):
        add_error(
            errors,
            "invalid_table_chunk",
            "Table chunk contains incompatible source types.",
            index,
        )


def validate_quality_metadata(
    chunk,
    errors,
    warnings,
):
    index = chunk.get("chunk_index")

    metadata = chunk["metadata"]

    confidence = metadata.get(
        "ocr_confidence"
    )

    if confidence is not None:
        if not (
            isinstance(confidence, (int, float))
            and isfinite(confidence)
            and 0 <= confidence <= 100
        ):
            add_error(
                errors,
                "invalid_ocr_confidence",
                "OCR confidence must be between 0 and 100.",
                index,
            )

    quality_status = metadata.get(
        "quality_status"
    )

    quality_warnings = metadata.get(
        "quality_warnings",
        [],
    )

    if quality_status not in {
        "unverified",
        "needs_review",
    }:
        add_error(
            errors,
            "invalid_quality_status",
            "Unsupported extraction quality status.",
            index,
        )

    if quality_warnings and quality_status != "needs_review":
        add_error(
            errors,
            "quality_status_mismatch",
            "Quality warnings require review status.",
            index,
        )

    if quality_status == "needs_review":
        add_warning(
            warnings,
            "extraction_quality_review",
            "Chunk contains extraction quality warnings.",
            index,
        )

    if metadata.get("content_type") == "marginal_text":
        add_warning(
            warnings,
            "retained_marginal_text",
            "Marginal text remains in the chunk output.",
            index,
        )


def validate_atomic_source_coverage(
    structural_segments,
    semantic_segments,
    errors,
):
    structural_lookup = build_unit_lookup(
        structural_segments
    )

    fragments_by_parent = defaultdict(list)

    for segment in semantic_segments:
        for unit in segment["units"]:
            parent_id = (
                unit.get("parent_unit_id")
                or unit["unit_id"]
            )

            fragments_by_parent[
                parent_id
            ].append(unit)

    expected_parents = set(structural_lookup)

    actual_parents = set(fragments_by_parent)

    missing_parents = (
        expected_parents - actual_parents
    )

    unexpected_parents = (
        actual_parents - expected_parents
    )

    for parent_id in sorted(missing_parents):
        add_error(
            errors,
            "missing_structural_unit",
            "Structural source unit was lost.",
            unit_id=parent_id,
        )

    for parent_id in sorted(unexpected_parents):
        add_error(
            errors,
            "unexpected_structural_unit",
            "Unknown structural source unit was introduced.",
            unit_id=parent_id,
        )

    for parent_id in sorted(
        expected_parents & actual_parents
    ):
        original_unit = structural_lookup[
            parent_id
        ]

        original_text = original_unit["text"]

        original_reference = original_unit[
            "source_reference"
        ]

        fragments = sorted(
            fragments_by_parent[parent_id],
            key=lambda unit: unit[
                "source_reference"
            ]["source_char_start"],
        )

        cursor = original_reference.get(
            "source_char_start",
            0,
        )

        for fragment in fragments:
            reference = fragment[
                "source_reference"
            ]

            start = reference[
                "source_char_start"
            ]

            end = reference[
                "source_char_end"
            ]

            if (
                start != cursor
                or end - start != len(fragment["text"])
            ):
                add_error(
                    errors,
                    "structural_fragment_offset_mismatch",
                    "Source fragments contain a gap or overlap.",
                    unit_id=fragment["unit_id"],
                )

            cursor = end

        reconstructed_text = "".join(
            fragment["text"]
            for fragment in fragments
        )

        if reconstructed_text != original_text:
            add_error(
                errors,
                "structural_text_loss",
                "Atomic fragments do not reconstruct the original unit.",
                unit_id=parent_id,
            )

        expected_end = original_reference.get(
            "source_char_end",
            len(original_text),
        )

        if cursor != expected_end:
            add_error(
                errors,
                "incomplete_structural_offsets",
                "Structural source offsets are incomplete.",
                unit_id=parent_id,
            )

    return {
        "expected_structural_units": len(
            expected_parents
        ),

        "actual_structural_units": len(
            actual_parents
        ),

        "missing_structural_units": len(
            missing_parents
        ),

        "unexpected_structural_units": len(
            unexpected_parents
        ),
    }


def validate_document_coverage(
    chunks,
    structural_segments,
    document,
    errors,
):
    expected_sources = set()

    for page in document.get("pages", []):
        page_number = page["page_number"]

        content = page.get("content", {})

        for extraction_type in (
            "native_text",
            "ocr_text",
        ):
            extraction = (
                content.get(extraction_type)
                or {}
            )

            for block in extraction.get(
                "content_blocks",
                [],
            ):
                metadata = block.get(
                    "metadata",
                    {},
                )

                text = block.get(
                    "normalized_text",
                    block.get("text", ""),
                )

                if (
                    metadata.get("excluded_from_indexing")
                    or not text
                    or not text.strip()
                ):
                    continue

                expected_sources.add((
                    page_number,
                    "text_block",
                    block["block_id"],
                ))

        for table in content.get("tables") or []:
            expected_sources.add((
                page_number,
                "table",
                table["table_id"],
            ))

    actual_sources = set()

    redundant_sources = set()

    for chunk in chunks:
        for reference in chunk["metadata"].get(
            "source_references",
            [],
        ):
            source_type = reference.get(
                "source_type"
            )

            source_id = (
                reference.get("table_id")
                if source_type == "table"
                else reference.get("block_id")
            )

            actual_sources.add((
                reference["page_number"],
                source_type,
                source_id,
            ))

            for redundant in reference.get(
                "redundant_text_source_references",
                [],
            ):
                redundant_sources.add((
                    redundant["page_number"],
                    "text_block",
                    redundant["block_id"],
                ))

    represented_sources = (
        actual_sources | redundant_sources
    )

    missing_sources = (
        expected_sources - represented_sources
    )

    for page_number, source_type, source_id in sorted(
        missing_sources
    ):
        add_error(
            errors,
            "missing_retained_document_source",
            (
                f"Page {page_number}: "
                f"{source_type} {source_id} "
                "is missing from final chunks."
            ),
            unit_id=source_id,
        )

    structural_source_ids = {
        unit["unit_id"]
        for segment in structural_segments
        for unit in segment["units"]
    }

    return {
        "expected_document_sources": len(
            expected_sources
        ),

        "represented_expected_sources": len(
            expected_sources & represented_sources
        ),

        "direct_document_sources": len(
            actual_sources
        ),

        "redundant_document_sources": len(
            redundant_sources
        ),

        "missing_document_sources": len(
            missing_sources
        ),

        "total_structural_source_units": len(
            structural_source_ids
        ),

        "coverage_percentage": round(
            (
                len(
                    expected_sources
                    & represented_sources
                )
                / len(expected_sources)
                * 100
            )
            if expected_sources
            else 100.0,
            4,
        ),
    }


def validate_chunks(
    chunks,
    structural_segments,
    semantic_segments,
    document=None,
):
    start_time = perf_counter()

    errors = []

    warnings = []

    logger.info(
        "chunk_validation_started",
        total_chunks=len(chunks),
        version=VALIDATION_VERSION,
    )

    if document is None:
        raise ValueError(
            "V2 validation requires the enriched document."
        )

    if not chunks:
        add_error(
            errors,
            "no_chunks",
            "No final chunks were produced.",
        )

    document_checksum = document[
        "document_metadata"
    ]["checksum_sha256"]

    page_lookup = build_page_lookup(document)

    source_lookup = build_document_source_lookup(
        document
    )

    atomic_lookup = build_unit_lookup(
        semantic_segments
    )

    expected_unit_ids = get_ordered_unit_ids(
        semantic_segments
    )

    actual_unit_ids = []

    chunk_ids = []

    for index, chunk in enumerate(chunks):
        metadata = chunk.get("metadata", {})

        chunk_ids.append(
            chunk.get("chunk_id")
        )

        actual_unit_ids.extend(
            metadata.get("source_unit_ids", [])
        )

        validate_chunk_identity(
            chunk,
            index,
            document_checksum,
            errors,
        )

        validate_chunk_text(
            chunk,
            errors,
            warnings,
        )

        validate_chunk_source_references(
            chunk,
            atomic_lookup,
            source_lookup,
            page_lookup,
            errors,
        )

        validate_page_metadata(
            chunk,
            errors,
        )

        validate_structural_context(
            chunk,
            errors,
        )

        validate_quality_metadata(
            chunk,
            errors,
            warnings,
        )

    duplicate_chunk_ids = [
        chunk_id
        for chunk_id, count in Counter(
            chunk_ids
        ).items()
        if count > 1
    ]

    if duplicate_chunk_ids:
        add_error(
            errors,
            "duplicate_chunk_ids",
            f"Found {len(duplicate_chunk_ids)} duplicate IDs.",
        )

    expected_counter = Counter(
        expected_unit_ids
    )

    actual_counter = Counter(
        actual_unit_ids
    )

    missing_units = (
        expected_counter - actual_counter
    )

    unexpected_units = (
        actual_counter - expected_counter
    )

    if missing_units:
        add_error(
            errors,
            "missing_atomic_units",
            f"Missing {sum(missing_units.values())} atomic units.",
        )

    if unexpected_units:
        add_error(
            errors,
            "unexpected_atomic_units",
            f"Found {sum(unexpected_units.values())} unexpected units.",
        )

    if expected_unit_ids != actual_unit_ids:
        add_error(
            errors,
            "atomic_unit_order_mismatch",
            "Final chunk source ordering differs from semantic output.",
        )

    structural_coverage = (
        validate_atomic_source_coverage(
            structural_segments,
            semantic_segments,
            errors,
        )
    )

    document_coverage = (
        validate_document_coverage(
            chunks,
            structural_segments,
            document,
            errors,
        )
    )

    try:
        json.dumps(
            chunks,
            ensure_ascii=False,
            allow_nan=False,
        )

    except (TypeError, ValueError) as exception:
        add_error(
            errors,
            "json_serialization_failed",
            type(exception).__name__,
        )

    error_distribution = dict(
        Counter(
            error["error_type"]
            for error in errors
        )
    )

    warning_distribution = dict(
        Counter(
            warning["warning_type"]
            for warning in warnings
        )
    )

    processing_time_ms = round(
        (perf_counter() - start_time) * 1000,
        2,
    )

    result = {
        "validation_version": VALIDATION_VERSION,

        "is_valid": not errors,

        "total_chunks": len(chunks),

        "expected_source_units": len(
            expected_unit_ids
        ),

        "actual_source_units": len(
            actual_unit_ids
        ),

        "missing_source_units": sum(
            missing_units.values()
        ),

        "unexpected_source_units": sum(
            unexpected_units.values()
        ),

        "duplicate_chunk_ids": len(
            duplicate_chunk_ids
        ),

        "source_order_preserved": (
            expected_unit_ids == actual_unit_ids
        ),

        "structural_coverage": structural_coverage,

        "document_coverage": document_coverage,

        "total_errors": len(errors),

        "total_warnings": len(warnings),

        "error_distribution": error_distribution,

        "warning_distribution": warning_distribution,

        "errors": errors,

        "warnings": warnings,

        "processing_time_ms": processing_time_ms,
    }

    logger.info(
        "chunk_validation_completed",

        validation_passed=result["is_valid"],

        total_chunks=len(chunks),

        total_errors=len(errors),

        total_warnings=len(warnings),

        missing_source_units=result[
            "missing_source_units"
        ],

        unexpected_source_units=result[
            "unexpected_source_units"
        ],

        document_coverage_percentage=(
            document_coverage[
                "coverage_percentage"
            ]
        ),

        processing_time_ms=processing_time_ms,
    )

    return result
