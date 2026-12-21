
import hashlib
import uuid

from collections import Counter
from copy import deepcopy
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
    get_common_heading_path,
    get_heading_paths,
    get_unique_values,
    get_dominant_language,
)


logger = structlog.get_logger(__name__)

CHUNKING_STRATEGY = "structure_aware_semantic"
CHUNKING_VERSION = "sasc-v2.0"


def calculate_content_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def generate_chunk_id(
    document_checksum,
    chunk_index,
    content_hash,
):
    identity = (
        f"arags:"
        f"{document_checksum}:"
        f"{CHUNKING_VERSION}:"
        f"{chunk_index}:"
        f"{content_hash}"
    )

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            identity,
        )
    )


def get_document_metadata(document):
    metadata = document.get(
        "document_metadata",
        {},
    )

    checksum = metadata.get(
        "checksum_sha256"
    )

    if not checksum:
        raise ValueError(
            "Document checksum is missing."
        )

    return metadata


def build_page_lookup(document):
    return {
        page["page_number"]: page
        for page in document.get("pages", [])
    }


def resolve_content_type(units):
    content_types = get_unique_values(
        unit.get("content_type")
        for unit in units
    )

    if not content_types:
        return "unknown"

    if len(content_types) == 1:
        return content_types[0]

    return "mixed"


def resolve_extraction_method(units):
    methods = get_unique_values(
        unit.get("extraction_method")
        for unit in units
    )

    if not methods:
        return None

    if len(methods) == 1:
        return methods[0]

    return "mixed"


def calculate_ocr_confidence(units):
    weighted_confidence = 0.0
    total_weight = 0

    for unit in units:
        if unit.get(
            "extraction_method"
        ) != "ocr":
            continue

        confidence = unit.get(
            "ocr_confidence"
        )

        if not isinstance(
            confidence,
            (int, float),
        ):
            continue

        if (
            not isfinite(confidence)
            or not 0 <= confidence <= 100
        ):
            continue

        weight = len(
            unit["text"].strip()
        )

        if weight == 0:
            continue

        weighted_confidence += (
            confidence * weight
        )

        total_weight += weight

    if total_weight == 0:
        return None

    return round(
        weighted_confidence / total_weight,
        4,
    )


def build_language_distribution(units):
    distribution = Counter()

    for unit in units:
        language = (
            unit.get("language")
            or "unknown"
        )

        distribution[language] += len(
            unit["text"]
        )

    return dict(distribution)


def build_source_references(units):
    references = []

    previous_unit = None

    chunk_offset = 0

    for unit in units:
        reference = deepcopy(
            unit["source_reference"]
        )

        if previous_unit is not None:
            previous_reference = (
                previous_unit["source_reference"]
            )

            previous_key = (
                previous_reference.get("page_number"),
                previous_reference.get("source_type"),
                previous_reference.get("block_id"),
                previous_reference.get("table_id"),
            )

            current_key = (
                reference.get("page_number"),
                reference.get("source_type"),
                reference.get("block_id"),
                reference.get("table_id"),
            )

            if previous_key != current_key:
                chunk_offset += 2

        reference.update({
            "unit_id": unit["unit_id"],

            "parent_unit_id": unit.get(
                "parent_unit_id"
            ),

            "section_id": unit.get(
                "section_id"
            ),

            "root_section_id": unit.get(
                "root_section_id"
            ),

            "heading_path": list(
                unit.get("heading_path")
                or []
            ),

            "content_type": unit.get(
                "content_type"
            ),

            "language": unit.get(
                "language"
            ),

            "extraction_method": unit.get(
                "extraction_method"
            ),

            "ocr_confidence": unit.get(
                "ocr_confidence"
            ),

            "chunk_char_start": chunk_offset,

            "chunk_char_end": (
                chunk_offset + len(unit["text"])
            ),
        })

        chunk_offset += len(
            unit["text"]
        )

        references.append(reference)

        previous_unit = unit

    return references


def build_page_references(
    source_references,
):
    references_by_page = {}

    for reference in source_references:
        page_number = reference[
            "page_number"
        ]

        page_reference = (
            references_by_page.setdefault(
                page_number,
                {
                    "page_number": page_number,
                    "block_ids": [],
                    "table_ids": [],
                    "line_start": None,
                    "line_end": None,
                    "source_unit_count": 0,
                },
            )
        )

        block_id = reference.get(
            "block_id"
        )

        table_id = reference.get(
            "table_id"
        )

        if (
            block_id
            and block_id
            not in page_reference["block_ids"]
        ):
            page_reference["block_ids"].append(
                block_id
            )

        if (
            table_id
            and table_id
            not in page_reference["table_ids"]
        ):
            page_reference["table_ids"].append(
                table_id
            )

        line_start = reference.get(
            "line_start"
        )

        line_end = reference.get(
            "line_end"
        )

        if isinstance(line_start, int):
            current_start = page_reference[
                "line_start"
            ]

            page_reference["line_start"] = (
                line_start
                if current_start is None
                else min(
                    current_start,
                    line_start,
                )
            )

        if isinstance(line_end, int):
            current_end = page_reference[
                "line_end"
            ]

            page_reference["line_end"] = (
                line_end
                if current_end is None
                else max(
                    current_end,
                    line_end,
                )
            )

        page_reference[
            "source_unit_count"
        ] += 1

    return [
        references_by_page[page_number]
        for page_number in sorted(
            references_by_page
        )
    ]


def build_quality_metadata(
    units,
    page_lookup,
):
    warnings = []

    settings = get_settings()

    page_numbers = sorted({
        unit["source_reference"][
            "page_number"
        ]
        for unit in units
    })

    for page_number in page_numbers:
        page = page_lookup.get(
            page_number,
            {},
        )

        ocr_quality = (
            page.get("ocr_quality")
            or {}
        )

        quality_status = ocr_quality.get(
            "quality_status"
        )

        if quality_status in {
            "needs_review",
            "failed",
        }:
            warnings.append({
                "type": "ocr_page_quality",

                "page_number": page_number,

                "quality_status": quality_status,

                "average_confidence": (
                    ocr_quality.get(
                        "average_confidence"
                    )
                ),

                "issues": list(
                    ocr_quality.get("issues")
                    or []
                ),
            })

    reviewed_tables = set()

    for unit in units:
        reference = unit[
            "source_reference"
        ]

        if reference.get(
            "source_type"
        ) != "table":
            continue

        table_id = reference.get(
            "table_id"
        )

        if table_id in reviewed_tables:
            continue

        reviewed_tables.add(table_id)

        quality_status = reference.get(
            "quality_status"
        )

        if quality_status in {
            "needs_review",
            "unverified",
            "failed",
        }:
            warnings.append({
                "type": "table_quality",

                "page_number": reference[
                    "page_number"
                ],

                "table_id": table_id,

                "quality_status": quality_status,
            })

    ocr_confidence = (
        calculate_ocr_confidence(units)
    )

    if (
        ocr_confidence is not None
        and ocr_confidence
        < settings.ocr_confidence_threshold
    ):
        warnings.append({
            "type": "low_chunk_ocr_confidence",

            "average_confidence": ocr_confidence,

            "confidence_threshold": (
                settings.ocr_confidence_threshold
            ),
        })

    return {
        "quality_status": (
            "needs_review"
            if warnings
            else "unverified"
        ),

        "quality_warnings": warnings,

        "ocr_confidence": ocr_confidence,
    }


def validate_source_references(
    text,
    units,
    source_references,
):
    if len(units) != len(source_references):
        raise ValueError(
            "Source reference count mismatch."
        )

    previous_end = 0

    for unit, reference in zip(
        units,
        source_references,
    ):
        start = reference[
            "chunk_char_start"
        ]

        end = reference[
            "chunk_char_end"
        ]

        if not (
            0 <= start <= end <= len(text)
        ):
            raise ValueError(
                "Invalid chunk character offsets."
            )

        if start < previous_end:
            raise ValueError(
                "Overlapping chunk source offsets."
            )

        gap = text[previous_end:start]

        if gap not in {"", "\n\n"}:
            raise ValueError(
                "Unexpected text between source units."
            )

        if text[start:end] != unit["text"]:
            raise ValueError(
                "Source reference text mismatch."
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
            and source_start >= 0
            and source_end >= source_start
            and source_end - source_start
            == len(unit["text"])
        ):
            raise ValueError(
                "Invalid original source offsets."
            )

        previous_end = end

    if previous_end != len(text):
        raise ValueError(
            "Incomplete chunk character coverage."
        )


def build_chunk(
    optimized_chunk,
    document_metadata,
    page_lookup,
    chunk_index,
):
    settings = get_settings()

    units = optimized_chunk.get(
        "units",
        [],
    )

    if not units:
        raise ValueError(
            "Cannot build a chunk without units."
        )

    text = join_units(units)

    if not text.strip():
        raise ValueError(
            "Cannot build an empty chunk."
        )

    token_count = count_tokens(text)

    embedding_token_count = (
        count_embedding_tokens(text)
    )

    if (
        embedding_token_count
        > settings.chunk_max_tokens
    ):
        raise ValueError(
            "Chunk exceeds maximum token limit."
        )

    if token_count != optimized_chunk[
        "token_count"
    ]:
        raise ValueError(
            "Optimizer token count mismatch."
        )

    if embedding_token_count != optimized_chunk[
        "embedding_token_count"
    ]:
        raise ValueError(
            "Optimizer embedding token count mismatch."
        )

    content_hash = calculate_content_hash(
        text
    )

    document_checksum = document_metadata[
        "checksum_sha256"
    ]

    chunk_id = generate_chunk_id(
        document_checksum,
        chunk_index,
        content_hash,
    )

    source_references = (
        build_source_references(units)
    )

    validate_source_references(
        text,
        units,
        source_references,
    )

    page_references = (
        build_page_references(
            source_references
        )
    )

    page_numbers = [
        reference["page_number"]
        for reference in page_references
    ]

    for page_number in page_numbers:
        if page_number not in page_lookup:
            raise ValueError(
                f"Unknown source page: {page_number}"
            )

    heading_path = (
        get_common_heading_path(units)
    )

    heading_paths = get_heading_paths(
        units
    )

    section_ids = get_unique_values(
        unit.get("section_id")
        for unit in units
    )

    root_section_ids = get_unique_values(
        unit.get("root_section_id")
        for unit in units
    )

    if len(root_section_ids) > 1:
        raise ValueError(
            "Chunk contains incompatible root sections."
        )

    root_section_id = (
        root_section_ids[0]
        if root_section_ids
        else None
    )

    section_id = (
        section_ids[0]
        if len(section_ids) == 1
        else root_section_id
    )

    quality = build_quality_metadata(
        units,
        page_lookup,
    )

    content_type = resolve_content_type(
        units
    )

    content_types = get_unique_values(
        unit.get("content_type")
        for unit in units
    )

    file_name = (
        document_metadata.get("file_name")
        or document_metadata.get("filename")
    )

    metadata = {
        # Document identity

        "document_checksum": document_checksum,

        "file_name": file_name,

        "file_type": document_metadata.get(
            "file_type",
            "pdf",
        ),

        "document_title": document_metadata.get(
            "title"
        ),

        "document_author": document_metadata.get(
            "author"
        ),

        "content_hash": content_hash,

        # Source location

        "page_start": page_numbers[0],

        "page_end": page_numbers[-1],

        "page_numbers": page_numbers,

        "page_count": len(page_numbers),

        "is_cross_page": len(page_numbers) > 1,

        "page_references": page_references,

        # Structural context

        "section_id": section_id,

        "root_section_id": root_section_id,

        "section_ids": section_ids,

        "heading": (
            heading_path[0]
            if heading_path
            else None
        ),

        "subheading": (
            heading_path[-1]
            if len(heading_path) > 1
            else None
        ),

        "heading_path": heading_path,

        "heading_paths": heading_paths,

        "context_type": optimized_chunk.get(
            "context_type"
        ),

        # Content information

        "content_type": content_type,

        "content_types": content_types,

        "segment_type": optimized_chunk.get(
            "segment_type"
        ),

        "language": get_dominant_language(
            units
        ),

        "language_distribution": (
            build_language_distribution(units)
        ),

        "extraction_method": (
            resolve_extraction_method(units)
        ),

        # Text statistics

        "token_count": token_count,

        "embedding_token_count": (
            embedding_token_count
        ),

        "character_count": len(text),

        "word_count": len(text.split()),

        "is_small_chunk": (
            embedding_token_count
            < settings.chunk_min_tokens
        ),

        # Processing provenance

        "segment_id": optimized_chunk[
            "segment_id"
        ],

        "structural_segment_id": (
            optimized_chunk.get(
                "structural_segment_id"
            )
        ),

        "semantic_segment_id": (
            optimized_chunk.get(
                "semantic_segment_id"
            )
        ),

        "partition_index": optimized_chunk.get(
            "partition_index"
        ),

        "total_partitions": optimized_chunk.get(
            "total_partitions"
        ),

        "boundary_reason": optimized_chunk.get(
            "boundary_reason"
        ),

        "boundary_similarity": optimized_chunk.get(
            "boundary_similarity"
        ),

        "optimization_reason": optimized_chunk.get(
            "optimization_reason"
        ),

        "chunking_strategy": CHUNKING_STRATEGY,

        "chunking_version": CHUNKING_VERSION,

        # Citation provenance

        "source_references": source_references,

        "source_unit_ids": [
            unit["unit_id"]
            for unit in units
        ],

        "source_unit_count": len(units),

        # Extraction quality

        "ocr_confidence": quality[
            "ocr_confidence"
        ],

        "quality_status": quality[
            "quality_status"
        ],

        "quality_warnings": quality[
            "quality_warnings"
        ],
    }

    return {
        "chunk_id": chunk_id,

        "chunk_index": chunk_index,

        "text": text,

        "metadata": metadata,
    }


def build_chunks(
    optimized_chunks,
    document,
):
    start_time = perf_counter()

    logger.info(
        "chunk_construction_started",

        total_optimized_chunks=len(
            optimized_chunks
        ),

        version=CHUNKING_VERSION,
    )

    document_metadata = (
        get_document_metadata(document)
    )

    page_lookup = build_page_lookup(
        document
    )

    chunks = []

    for chunk_index, optimized_chunk in enumerate(
        optimized_chunks
    ):
        chunk = build_chunk(
            optimized_chunk=optimized_chunk,

            document_metadata=document_metadata,

            page_lookup=page_lookup,

            chunk_index=chunk_index,
        )

        chunks.append(chunk)

    if not chunks:
        raise ValueError(
            "Chunk construction produced no chunks."
        )

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError(
            "Duplicate chunk IDs detected."
        )

    expected_unit_ids = [
        unit["unit_id"]
        for optimized_chunk in optimized_chunks
        for unit in optimized_chunk["units"]
    ]

    actual_unit_ids = [
        unit_id
        for chunk in chunks
        for unit_id in chunk["metadata"][
            "source_unit_ids"
        ]
    ]

    if expected_unit_ids != actual_unit_ids:
        raise ValueError(
            "Chunk construction modified source unit coverage."
        )

    content_type_distribution = Counter(
        chunk["metadata"]["content_type"]
        for chunk in chunks
    )

    language_distribution = Counter(
        chunk["metadata"]["language"]
        or "unknown"
        for chunk in chunks
    )

    quality_distribution = Counter(
        chunk["metadata"]["quality_status"]
        for chunk in chunks
    )

    total_processing_time_ms = (
        perf_counter() - start_time
    ) * 1000

    logger.info(
        "chunk_construction_completed",

        total_chunks=len(chunks),

        total_source_units=len(
            actual_unit_ids
        ),

        total_source_references=sum(
            len(
                chunk["metadata"][
                    "source_references"
                ]
            )
            for chunk in chunks
        ),

        content_type_distribution=dict(
            content_type_distribution
        ),

        language_distribution=dict(
            language_distribution
        ),

        quality_distribution=dict(
            quality_distribution
        ),

        cross_page_chunks=sum(
            chunk["metadata"]["is_cross_page"]
            for chunk in chunks
        ),

        total_processing_time_ms=round(
            total_processing_time_ms,
            2,
        ),

        validation_passed=True,
    )

    return chunks
