
from collections import Counter
from statistics import mean, median
from time import perf_counter

import structlog

from core.config import get_settings

from infrastructure.models.tokenizer_service import (
    count_tokens,
    count_embedding_tokens,
)

from modules.ingestion.chunking.semantic_segmenter import (
    join_units,
    get_source_key,
    get_common_heading_path,
    get_heading_paths,
    get_unique_values,
    get_dominant_language,
    can_split_between,
    is_heading_unit,
)


logger = structlog.get_logger(__name__)

CHUNK_OPTIMIZATION_VERSION = "2.0"


def get_chunk_token_count(units):
    if not units:
        return 0

    return count_tokens(
        join_units(units)
    )


def get_chunk_embedding_token_count(units):
    if not units:
        return 0

    return count_embedding_tokens(
        join_units(units)
    )


def fits_token_limit(
    units,
    maximum_tokens,
):
    return (
        get_chunk_embedding_token_count(units)
        <= maximum_tokens
    )


def get_boundary_type(
    previous_unit,
    next_unit,
):
    if previous_unit is None:
        return "segment_start"

    if next_unit is None:
        return "segment_end"

    if not can_split_between(
        previous_unit,
        next_unit,
    ):
        return "protected_boundary"

    if is_heading_unit(next_unit):
        return "subsection_boundary"

    if (
        get_source_key(previous_unit)
        != get_source_key(next_unit)
    ):
        return "source_block_boundary"

    return "sentence_boundary"


def calculate_boundary_penalty(
    previous_unit,
    next_unit,
):
    boundary_type = get_boundary_type(
        previous_unit,
        next_unit,
    )

    penalties = {
        "segment_start": 0.0,
        "segment_end": 0.0,
        "subsection_boundary": 0.0,
        "source_block_boundary": 0.05,
        "sentence_boundary": 0.15,
        "protected_boundary": 10.0,
    }

    return penalties.get(
        boundary_type,
        0.20,
    )


def validate_atomic_units(
    units,
    maximum_tokens,
):
    for unit in units:
        unit_id = unit.get("unit_id")

        if not unit_id:
            raise ValueError(
                "Atomic unit is missing unit_id."
            )

        text = unit.get("text")

        if not isinstance(text, str):
            raise ValueError(
                f"Invalid text in atomic unit: {unit_id}"
            )

        token_count = (
            count_embedding_tokens(text)
        )

        if token_count > maximum_tokens:
            raise ValueError(
                f"Atomic unit {unit_id} exceeds "
                f"the maximum token limit: "
                f"{token_count} > {maximum_tokens}"
            )


def calculate_chunk_cost(
    token_count,
    minimum_tokens,
    target_tokens,
    boundary_penalty,
):
    size_difference = (
        token_count - target_tokens
    ) / target_tokens

    size_cost = size_difference ** 2

    small_chunk_penalty = 0.0

    if token_count < minimum_tokens:
        shortfall = (
            minimum_tokens - token_count
        ) / minimum_tokens

        small_chunk_penalty = (
            2.0 * shortfall ** 2
        )

    return (
        size_cost
        + small_chunk_penalty
        + boundary_penalty
    )


def partition_units(
    units,
    minimum_tokens,
    target_tokens,
    maximum_tokens,
):
    if not units:
        return []

    validate_atomic_units(
        units,
        maximum_tokens,
    )

    # Preserve an existing meaningful segment
    # when it already fits the maximum size.

    if fits_token_limit(
        units,
        maximum_tokens,
    ):
        return [list(units)]

    total_units = len(units)

    # Dynamic programming:
    #
    # costs[i] represents the minimum estimated
    # partitioning cost for units[i:].
    #
    # next_positions[i] records the selected
    # ending position of the next chunk.

    costs = [
        float("inf")
    ] * (total_units + 1)

    next_positions = [
        None
    ] * (total_units + 1)

    costs[total_units] = 0.0

    token_cache = {}

    def get_range_tokens(start, end):
        key = (start, end)

        if key not in token_cache:
            token_cache[key] = (
                get_chunk_embedding_token_count(
                    units[start:end]
                )
            )

        return token_cache[key]

    for start in range(
        total_units - 1,
        -1,
        -1,
    ):
        for end in range(
            start + 1,
            total_units + 1,
        ):
            token_count = get_range_tokens(
                start,
                end,
            )

            if token_count > maximum_tokens:
                # Token counts are generally
                # increasing as text is added.
                # The final validation still
                # checks every emitted chunk.
                break

            candidate_units = units[start:end]

            candidate_text = join_units(
                candidate_units
            )

            if not candidate_text.strip():
                continue

            previous_unit = units[end - 1]

            next_unit = (
                units[end]
                if end < total_units
                else None
            )

            boundary_penalty = (
                calculate_boundary_penalty(
                    previous_unit,
                    next_unit,
                )
            )

            chunk_cost = calculate_chunk_cost(
                token_count=token_count,

                minimum_tokens=minimum_tokens,

                target_tokens=target_tokens,

                boundary_penalty=boundary_penalty,
            )

            total_cost = (
                chunk_cost
                + costs[end]
            )

            if total_cost < costs[start]:
                costs[start] = total_cost

                next_positions[start] = end

    if next_positions[0] is None:
        raise ValueError(
            "Unable to partition semantic segment "
            "within the maximum token limit."
        )

    partitions = []

    position = 0

    while position < total_units:
        next_position = (
            next_positions[position]
        )

        if (
            next_position is None
            or next_position <= position
        ):
            raise ValueError(
                "Invalid chunk partition boundary."
            )

        partition = units[
            position:next_position
        ]

        if not fits_token_limit(
            partition,
            maximum_tokens,
        ):
            raise ValueError(
                "Partition exceeds maximum tokens."
            )

        partitions.append(
            list(partition)
        )

        position = next_position

    return partitions


def partition_table_units(
    units,
    minimum_tokens,
    target_tokens,
    maximum_tokens,
):
    # Tables remain independent.
    #
    # The semantic segmenter has already
    # split oversized tables into row-level
    # units wherever possible.

    return partition_units(
        units=units,

        minimum_tokens=minimum_tokens,

        target_tokens=target_tokens,

        maximum_tokens=maximum_tokens,
    )


def rebalance_small_partitions(
    partitions,
    minimum_tokens,
    maximum_tokens,
):
    if len(partitions) <= 1:
        return partitions

    partitions = [
        list(partition)
        for partition in partitions
    ]

    index = 0

    while index < len(partitions):
        current = partitions[index]

        current_tokens = (
            get_chunk_embedding_token_count(
                current
            )
        )

        if current_tokens >= minimum_tokens:
            index += 1
            continue

        merge_candidates = []

        # Try merging with the previous chunk.

        if index > 0:
            merged_previous = (
                partitions[index - 1]
                + current
            )

            if fits_token_limit(
                merged_previous,
                maximum_tokens,
            ):
                merge_candidates.append({
                    "direction": "previous",

                    "units": merged_previous,

                    "token_count": (
                        get_chunk_embedding_token_count(
                            merged_previous
                        )
                    ),
                })

        # Try merging with the next chunk.

        if index + 1 < len(partitions):
            merged_next = (
                current
                + partitions[index + 1]
            )

            if fits_token_limit(
                merged_next,
                maximum_tokens,
            ):
                merge_candidates.append({
                    "direction": "next",

                    "units": merged_next,

                    "token_count": (
                        get_chunk_embedding_token_count(
                            merged_next
                        )
                    ),
                })

        if not merge_candidates:
            index += 1
            continue

        selected = min(
            merge_candidates,
            key=lambda candidate: (
                candidate["token_count"]
            ),
        )

        if selected["direction"] == "previous":
            partitions[index - 1] = (
                selected["units"]
            )

            del partitions[index]

            index = max(
                0,
                index - 1,
            )

        else:
            partitions[index] = (
                selected["units"]
            )

            del partitions[index + 1]

    return partitions


def create_optimized_chunk(
    semantic_segment,
    units,
    partition_index,
    total_partitions,
):
    if not units:
        raise ValueError(
            "Cannot create an empty optimized chunk."
        )

    text = join_units(units)

    if not text.strip():
        raise ValueError(
            "Optimized chunk contains no text."
        )

    section_ids = get_unique_values(
        unit.get("section_id")
        for unit in units
    )

    root_section_id = (
        semantic_segment.get(
            "root_section_id"
        )
    )

    section_id = (
        section_ids[0]
        if len(section_ids) == 1
        else root_section_id
    )

    page_numbers = sorted({
        unit["source_reference"][
            "page_number"
        ]
        for unit in units
    })

    heading_path = (
        get_common_heading_path(
            units
        )
    )

    token_count = count_tokens(text)

    embedding_token_count = (
        count_embedding_tokens(text)
    )

    content_types = get_unique_values(
        unit.get("content_type")
        for unit in units
    )

    optimization_reason = (
        "preserved_semantic_segment"
        if total_partitions == 1
        else "token_budget_partition"
    )

    return {
        "segment_id": (
            semantic_segment["segment_id"]
        ),

        "semantic_segment_id": (
            semantic_segment["segment_id"]
        ),

        "structural_segment_id": (
            semantic_segment.get(
                "structural_segment_id"
            )
        ),

        "segment_type": (
            semantic_segment[
                "segment_type"
            ]
        ),

        "section_id": section_id,

        "root_section_id": root_section_id,

        "section_ids": section_ids,

        "section_key": (
            root_section_id,
            tuple(heading_path),
        ),

        "heading_path": heading_path,

        "heading_paths": (
            get_heading_paths(units)
        ),

        "context_type": (
            semantic_segment.get(
                "context_type"
            )
        ),

        "language": (
            get_dominant_language(units)
        ),

        "content_types": content_types,

        "page_numbers": page_numbers,

        "page_start": page_numbers[0],

        "page_end": page_numbers[-1],

        "partition_index": partition_index,

        "total_partitions": total_partitions,

        "boundary_reason": (
            semantic_segment.get(
                "boundary_reason"
            )
        ),

        "boundary_similarity": (
            semantic_segment.get(
                "boundary_similarity"
            )
        ),

        "optimization_reason": (
            optimization_reason
        ),

        "token_count": token_count,

        "embedding_token_count": (
            embedding_token_count
        ),

        "character_count": len(text),

        "unit_count": len(units),

        "units": list(units),

        "optimization_version": (
            CHUNK_OPTIMIZATION_VERSION
        ),
    }


def optimize_semantic_segment(
    semantic_segment,
):
    settings = get_settings()

    units = semantic_segment.get(
        "units",
        [],
    )

    if not units:
        raise ValueError(
            "Semantic segment contains no units."
        )

    segment_type = semantic_segment[
        "segment_type"
    ]

    if segment_type == "table":
        partitions = partition_table_units(
            units=units,

            minimum_tokens=(
                settings.chunk_min_tokens
            ),

            target_tokens=(
                settings.chunk_target_tokens
            ),

            maximum_tokens=(
                settings.chunk_max_tokens
            ),
        )

    else:
        partitions = partition_units(
            units=units,

            minimum_tokens=(
                settings.chunk_min_tokens
            ),

            target_tokens=(
                settings.chunk_target_tokens
            ),

            maximum_tokens=(
                settings.chunk_max_tokens
            ),
        )

    partitions = rebalance_small_partitions(
        partitions=partitions,

        minimum_tokens=(
            settings.chunk_min_tokens
        ),

        maximum_tokens=(
            settings.chunk_max_tokens
        ),
    )

    optimized_chunks = []

    for index, partition in enumerate(
        partitions,
        start=1,
    ):
        optimized_chunk = (
            create_optimized_chunk(
                semantic_segment=(
                    semantic_segment
                ),

                units=partition,

                partition_index=index,

                total_partitions=len(
                    partitions
                ),
            )
        )

        optimized_chunks.append(
            optimized_chunk
        )

    return optimized_chunks


def validate_optimized_chunks(
    semantic_segments,
    optimized_chunks,
):
    settings = get_settings()

    errors = []

    expected_units = [
        unit
        for segment in semantic_segments
        for unit in segment["units"]
    ]

    actual_units = [
        unit
        for chunk in optimized_chunks
        for unit in chunk["units"]
    ]

    expected_ids = [
        unit["unit_id"]
        for unit in expected_units
    ]

    actual_ids = [
        unit["unit_id"]
        for unit in actual_units
    ]

    expected_counts = Counter(
        expected_ids
    )

    actual_counts = Counter(
        actual_ids
    )

    missing_units = (
        expected_counts - actual_counts
    )

    unexpected_units = (
        actual_counts - expected_counts
    )

    if missing_units:
        errors.append(
            "missing_atomic_units"
        )

    if unexpected_units:
        errors.append(
            "unexpected_atomic_units"
        )

    if expected_ids != actual_ids:
        errors.append(
            "atomic_unit_order_mismatch"
        )

    if len(actual_ids) != len(
        set(actual_ids)
    ):
        errors.append(
            "duplicate_atomic_unit_ids"
        )

    for expected, actual in zip(
        expected_units,
        actual_units,
    ):
        if expected["text"] != actual["text"]:
            errors.append(
                "source_text_modified"
            )

            break

        if (
            expected["source_reference"]
            != actual["source_reference"]
        ):
            errors.append(
                "source_reference_modified"
            )

            break

    segment_lookup = {
        segment["segment_id"]: segment
        for segment in semantic_segments
    }

    chunks_by_segment = {}

    oversized_chunks = 0

    protected_boundary_splits = 0

    for chunk in optimized_chunks:
        units = chunk["units"]

        if not units:
            errors.append(
                "empty_optimized_chunk"
            )

            continue

        text = join_units(units)

        if not text.strip():
            errors.append(
                "empty_chunk_text"
            )

        actual_token_count = (
            count_embedding_tokens(text)
        )

        if (
            actual_token_count
            != chunk["embedding_token_count"]
        ):
            errors.append(
                "embedding_token_count_mismatch"
            )

        if (
            actual_token_count
            > settings.chunk_max_tokens
        ):
            oversized_chunks += 1

            errors.append(
                "maximum_token_limit_exceeded"
            )

        if count_tokens(text) != chunk["token_count"]:
            errors.append(
                "raw_token_count_mismatch"
            )

        root_sections = {
            unit.get("root_section_id")
            for unit in units
        }

        if len(root_sections) != 1:
            errors.append(
                "incompatible_root_sections"
            )

        segment_id = chunk[
            "semantic_segment_id"
        ]

        if segment_id not in segment_lookup:
            errors.append(
                "unknown_semantic_segment"
            )

            continue

        chunks_by_segment.setdefault(
            segment_id,
            [],
        ).append(chunk)

        if chunk["segment_type"] == "table":
            if any(
                unit.get("content_type")
                != "table"
                for unit in units
            ):
                errors.append(
                    "non_table_content_in_table_chunk"
                )

            table_ids = {
                unit["source_reference"].get(
                    "table_id"
                )
                for unit in units
            }

            if len(table_ids) != 1:
                errors.append(
                    "multiple_tables_in_table_chunk"
                )

    for segment_id, chunks in (
        chunks_by_segment.items()
    ):
        original_segment = segment_lookup[
            segment_id
        ]

        reconstructed_units = [
            unit
            for chunk in chunks
            for unit in chunk["units"]
        ]

        original_text = join_units(
            original_segment["units"]
        )

        reconstructed_text = join_units(
            reconstructed_units
        )

        if original_text != reconstructed_text:
            errors.append(
                "semantic_segment_reconstruction_failed"
            )

        for previous_chunk, next_chunk in zip(
            chunks,
            chunks[1:],
        ):
            previous_unit = (
                previous_chunk["units"][-1]
            )

            next_unit = (
                next_chunk["units"][0]
            )

            if not can_split_between(
                previous_unit,
                next_unit,
            ):
                protected_boundary_splits += 1

    return {
        "is_valid": not errors,

        "expected_atomic_units": len(
            expected_units
        ),

        "actual_atomic_units": len(
            actual_units
        ),

        "missing_atomic_units": sum(
            missing_units.values()
        ),

        "unexpected_atomic_units": sum(
            unexpected_units.values()
        ),

        "oversized_chunks": oversized_chunks,

        "protected_boundary_splits": (
            protected_boundary_splits
        ),

        "total_errors": len(errors),

        "errors": errors,
    }


def optimize_chunks(
    semantic_segments,
):
    settings = get_settings()

    start_time = perf_counter()

    logger.info(
        "chunk_optimization_started",

        total_semantic_segments=len(
            semantic_segments
        ),

        minimum_tokens=(
            settings.chunk_min_tokens
        ),

        target_tokens=(
            settings.chunk_target_tokens
        ),

        maximum_tokens=(
            settings.chunk_max_tokens
        ),

        version=(
            CHUNK_OPTIMIZATION_VERSION
        ),
    )

    optimized_chunks = []

    for semantic_segment in semantic_segments:
        optimized_chunks.extend(
            optimize_semantic_segment(
                semantic_segment
            )
        )

    if not optimized_chunks:
        raise ValueError(
            "Chunk optimization produced no chunks."
        )

    validation = validate_optimized_chunks(
        semantic_segments,
        optimized_chunks,
    )

    if not validation["is_valid"]:
        logger.error(
            "chunk_optimization_validation_failed",

            errors=validation["errors"],
        )

        raise ValueError(
            "Chunk optimization validation failed."
        )

    token_counts = [
        chunk["token_count"]
        for chunk in optimized_chunks
    ]

    embedding_token_counts = [
        chunk["embedding_token_count"]
        for chunk in optimized_chunks
    ]

    small_chunks = sum(
        token_count < settings.chunk_min_tokens
        for token_count in embedding_token_counts
    )

    segment_type_distribution = Counter(
        chunk["segment_type"]
        for chunk in optimized_chunks
    )

    optimization_distribution = Counter(
        chunk["optimization_reason"]
        for chunk in optimized_chunks
    )

    total_processing_time_ms = (
        perf_counter() - start_time
    ) * 1000

    logger.info(
        "chunk_optimization_completed",

        total_semantic_segments=len(
            semantic_segments
        ),

        total_optimized_chunks=len(
            optimized_chunks
        ),

        minimum_chunk_tokens=min(
            token_counts
        ),

        maximum_chunk_tokens=max(
            token_counts
        ),

        average_chunk_tokens=round(
            mean(token_counts),
            2,
        ),

        median_chunk_tokens=round(
            median(token_counts),
            2,
        ),

        maximum_embedding_tokens=max(
            embedding_token_counts
        ),

        small_chunks=small_chunks,

        oversized_chunks=validation[
            "oversized_chunks"
        ],

        protected_boundary_splits=validation[
            "protected_boundary_splits"
        ],

        segment_type_distribution=dict(
            segment_type_distribution
        ),

        optimization_distribution=dict(
            optimization_distribution
        ),

        missing_atomic_units=validation[
            "missing_atomic_units"
        ],

        unexpected_atomic_units=validation[
            "unexpected_atomic_units"
        ],

        total_processing_time_ms=round(
            total_processing_time_ms,
            2,
        ),

        validation_passed=True,
    )

    return optimized_chunks
