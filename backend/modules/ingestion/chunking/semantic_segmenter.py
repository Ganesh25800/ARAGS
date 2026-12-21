
import math
import re

from collections import Counter
from copy import deepcopy
from time import perf_counter

import structlog

from core.config import get_settings

from infrastructure.models.embedding_service import (
    generate_embeddings,
    cosine_similarity,
)

from infrastructure.models.tokenizer_service import (
    count_tokens,
    count_embedding_tokens,
    split_text_by_tokens,
)


logger = structlog.get_logger(__name__)

SEMANTIC_SEGMENTATION_VERSION = "2.0"

SEMANTIC_WINDOW_TARGET_TOKENS = 96
SEMANTIC_WINDOW_MINIMUM_TOKENS = 48

HEADING_TYPES = {
    "heading",
    "document_title",
    "document_metadata",
}

SENTENCE_BOUNDARY_PATTERN = re.compile(
    r"(?<=[.!?])\s+"
    r"|(?<=[。！？।])\s*"
    r"|\n+"
)


def get_source_key(unit):
    reference = unit.get(
        "source_reference",
        {},
    )

    return (
        reference.get("page_number"),
        reference.get("source_type"),
        reference.get("block_id"),
        reference.get("table_id"),
    )


def join_units(units):
    parts = []

    previous_unit = None

    for unit in units:
        text = unit["text"]

        if previous_unit is not None:
            if (
                get_source_key(previous_unit)
                != get_source_key(unit)
            ):
                parts.append("\n\n")

        parts.append(text)

        previous_unit = unit

    return "".join(parts)


def split_sentences(text):
    if not text:
        return []

    sentences = []

    start = 0

    for match in SENTENCE_BOUNDARY_PATTERN.finditer(
        text
    ):
        end = match.end()

        if end <= start:
            continue

        sentences.append(
            text[start:end]
        )

        start = end

    if start < len(text):
        sentences.append(
            text[start:]
        )

    if not sentences:
        sentences = [text]

    if "".join(sentences) != text:
        raise ValueError(
            "Sentence splitting modified source text."
        )

    return sentences


def split_oversized_text(
    text,
    maximum_tokens,
):
    if (
        count_embedding_tokens(text)
        <= maximum_tokens
    ):
        return [text]

    pieces = split_text_by_tokens(
        text,
        maximum_tokens,
    )

    if not pieces:
        raise ValueError(
            "Tokenizer returned no text pieces."
        )

    if "".join(pieces) != text:
        raise ValueError(
            "Token splitting modified source text."
        )

    for piece in pieces:
        if (
            count_embedding_tokens(piece)
            > maximum_tokens
        ):
            raise ValueError(
                "Token splitting produced an "
                "oversized text piece."
            )

    return pieces


def split_structural_unit(
    unit,
    maximum_tokens=None,
):
    settings = get_settings()

    maximum_tokens = (
        maximum_tokens
        or settings.chunk_max_tokens
    )

    text = unit["text"]

    content_type = unit.get(
        "content_type"
    )

    if not text:
        return []

    if content_type == "table":
        if (
            count_embedding_tokens(text)
            <= maximum_tokens
        ):
            initial_pieces = [text]

        else:
            initial_pieces = text.splitlines(
                keepends=True
            )

    elif content_type in HEADING_TYPES:
        initial_pieces = [text]

    else:
        initial_pieces = split_sentences(
            text
        )

    final_pieces = []

    for piece in initial_pieces:
        final_pieces.extend(
            split_oversized_text(
                piece,
                maximum_tokens,
            )
        )

    if "".join(final_pieces) != text:
        raise ValueError(
            "Structural unit splitting "
            "modified source text."
        )

    atomic_units = []

    original_reference = unit[
        "source_reference"
    ]

    current_offset = original_reference.get(
        "source_char_start",
        0,
    )

    for index, piece in enumerate(
        final_pieces,
        start=1,
    ):
        atomic_unit = deepcopy(unit)

        atomic_unit["unit_id"] = (
            f"{unit['unit_id']}_part_{index}"
        )

        atomic_unit["parent_unit_id"] = (
            unit["unit_id"]
        )

        atomic_unit["text"] = piece

        atomic_unit["token_count"] = (
            count_tokens(piece)
        )

        atomic_unit["embedding_token_count"] = (
            count_embedding_tokens(piece)
        )

        reference = atomic_unit[
            "source_reference"
        ]

        reference["source_char_start"] = (
            current_offset
        )

        reference["source_char_end"] = (
            current_offset + len(piece)
        )

        current_offset += len(piece)

        atomic_units.append(
            atomic_unit
        )

    expected_end = original_reference.get(
        "source_char_end",
        original_reference.get(
            "source_char_start",
            0,
        ) + len(text),
    )

    if current_offset != expected_end:
        raise ValueError(
            "Source character offsets "
            "are inconsistent."
        )

    return atomic_units


def prepare_atomic_units(
    structural_segment,
    maximum_tokens,
):
    atomic_units = []

    for unit in structural_segment["units"]:
        atomic_units.extend(
            split_structural_unit(
                unit,
                maximum_tokens,
            )
        )

    if not atomic_units:
        raise ValueError(
            "Structural segment contains "
            "no atomic units."
        )

    original_text = join_units(
        structural_segment["units"]
    )

    reconstructed_text = join_units(
        atomic_units
    )

    if original_text != reconstructed_text:
        raise ValueError(
            "Atomic unit preparation "
            "modified structural content."
        )

    return atomic_units


def get_common_heading_path(units):
    paths = [
        list(
            unit.get("heading_path")
            or []
        )
        for unit in units
    ]

    if not paths:
        return []

    common_path = list(paths[0])

    for path in paths[1:]:
        shared_length = 0

        for first, second in zip(
            common_path,
            path,
        ):
            if first != second:
                break

            shared_length += 1

        common_path = common_path[
            :shared_length
        ]

        if not common_path:
            break

    return common_path


def get_unique_values(values):
    result = []
    seen = set()

    for value in values:
        if value is None:
            continue

        if value not in seen:
            seen.add(value)
            result.append(value)

    return result


def get_heading_paths(units):
    paths = get_unique_values(
        tuple(
            unit.get("heading_path")
            or []
        )
        for unit in units
    )

    return [
        list(path)
        for path in paths
        if path
    ]


def get_dominant_language(units):
    counts = Counter()

    for unit in units:
        language = unit.get(
            "language"
        )

        if language:
            counts[language] += len(
                unit["text"]
            )

    if not counts:
        return None

    return counts.most_common(1)[0][0]


def is_heading_unit(unit):
    return (
        unit.get("content_type")
        in HEADING_TYPES
    )


def is_question_unit(unit):
    return (
        unit.get("content_type")
        == "question"
    )


def is_answer_unit(unit):
    return (
        unit.get("content_type")
        == "answer"
    )


def can_split_between(
    previous_unit,
    next_unit,
):
    if is_heading_unit(previous_unit):
        return False

    if (
        is_question_unit(previous_unit)
        and is_answer_unit(next_unit)
    ):
        return False

    if (
        get_source_key(previous_unit)
        == get_source_key(next_unit)
        and previous_unit.get("content_type")
        in {"question", "answer", "heading"}
    ):
        return False

    return True


def create_semantic_window(
    units,
    window_index,
):
    text = join_units(units)

    return {
        "window_index": window_index,

        "units": list(units),

        "text": text,

        "token_count": count_tokens(
            text
        ),

        "embedding_token_count": (
            count_embedding_tokens(text)
        ),

        "heading_path": (
            get_common_heading_path(
                units
            )
        ),

        "language": (
            get_dominant_language(
                units
            )
        ),

        "embedding_index": None,
    }


def build_semantic_windows(
    atomic_units,
    maximum_tokens,
):
    windows = []

    current_units = []

    window_target = min(
        SEMANTIC_WINDOW_TARGET_TOKENS,
        maximum_tokens,
    )

    for unit in atomic_units:
        if not current_units:
            current_units = [unit]
            continue

        candidate_units = (
            current_units + [unit]
        )

        candidate_tokens = (
            count_embedding_tokens(
                join_units(
                    candidate_units
                )
            )
        )

        current_tokens = count_tokens(
            join_units(current_units)
        )

        previous_unit = current_units[-1]

        boundary_allowed = (
            can_split_between(
                previous_unit,
                unit,
            )
        )

        force_split = (
            candidate_tokens
            > maximum_tokens
        )

        target_reached = (
            current_tokens
            >= window_target
        )

        new_heading = (
            is_heading_unit(unit)
            and current_tokens
            >= SEMANTIC_WINDOW_MINIMUM_TOKENS
        )

        should_split = (
            force_split
            or (
                boundary_allowed
                and (
                    target_reached
                    or new_heading
                )
            )
        )

        if should_split:
            windows.append(
                create_semantic_window(
                    current_units,
                    len(windows),
                )
            )

            current_units = [unit]

        else:
            current_units.append(unit)

    if current_units:
        windows.append(
            create_semantic_window(
                current_units,
                len(windows),
            )
        )

    return windows


def prepare_semantic_segments(
    structural_segments,
):
    settings = get_settings()

    prepared_segments = []

    embedding_texts = []

    statistics = Counter()

    for structural_segment in structural_segments:
        atomic_units = prepare_atomic_units(
            structural_segment,
            settings.chunk_max_tokens,
        )

        statistics[
            "total_atomic_units"
        ] += len(atomic_units)

        text = join_units(
            atomic_units
        )

        total_tokens = count_embedding_tokens(
            text
        )

        segment_type = structural_segment[
            "segment_type"
        ]

        skip_reason = None

        if segment_type == "table":
            skip_reason = "table_segment"

        elif (
            structural_segment.get(
                "context_type"
            )
            == "front_matter"
            and total_tokens
            <= settings.chunk_max_tokens
        ):
            skip_reason = "front_matter"

        elif (
            total_tokens
            <= settings.chunk_target_tokens
        ):
            skip_reason = "short_segment"

        elif len(atomic_units) == 1:
            skip_reason = "single_atomic_unit"

        windows = []

        if skip_reason is None:
            windows = build_semantic_windows(
                atomic_units,
                settings.chunk_max_tokens,
            )

            if len(windows) <= 1:
                skip_reason = (
                    "single_semantic_window"
                )

        if skip_reason is not None:
            statistics[
                "segments_skipped"
            ] += 1

            statistics[
                f"skipped_{skip_reason}"
            ] += 1

        else:
            statistics[
                "segments_requiring_embeddings"
            ] += 1

            for window in windows:
                window_text = window[
                    "text"
                ].strip()

                if not window_text:
                    continue

                window["embedding_index"] = (
                    len(embedding_texts)
                )

                embedding_texts.append(
                    window_text
                )

        prepared_segments.append({
            "structural_segment": (
                structural_segment
            ),

            "atomic_units": atomic_units,

            "windows": windows,

            "skip_reason": skip_reason,
        })

    statistics["embedding_inputs"] = (
        len(embedding_texts)
    )

    return (
        prepared_segments,
        embedding_texts,
        statistics,
    )


def create_semantic_segment(
    structural_segment,
    units,
    segment_index,
    boundary_reason,
    boundary_similarity=None,
):
    if not units:
        raise ValueError(
            "Cannot create an empty "
            "semantic segment."
        )

    section_ids = get_unique_values(
        unit.get("section_id")
        for unit in units
    )

    root_section_id = (
        structural_segment.get(
            "root_section_id"
        )
    )

    section_id = (
        section_ids[0]
        if len(section_ids) == 1
        else root_section_id
    )

    heading_path = (
        get_common_heading_path(
            units
        )
    )

    page_numbers = sorted({
        unit["source_reference"][
            "page_number"
        ]
        for unit in units
    })

    return {
        "segment_id": (
            f"{structural_segment['segment_id']}"
            f"_semantic_{segment_index}"
        ),

        "structural_segment_id": (
            structural_segment[
                "segment_id"
            ]
        ),

        "segment_type": (
            structural_segment[
                "segment_type"
            ]
        ),

        "section_id": section_id,

        "root_section_id": (
            root_section_id
        ),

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
            structural_segment.get(
                "context_type"
            )
        ),

        "language": (
            get_dominant_language(
                units
            )
        ),

        "page_numbers": page_numbers,

        "page_start": page_numbers[0],

        "page_end": page_numbers[-1],

        "boundary_reason": (
            boundary_reason
        ),

        "boundary_similarity": (
            round(
                boundary_similarity,
                4,
            )
            if boundary_similarity is not None
            else None
        ),

        "token_count": count_tokens(
            join_units(units)
        ),

        "unit_count": len(units),

        "units": list(units),

        "segmentation_version": (
            SEMANTIC_SEGMENTATION_VERSION
        ),
    }


def get_window_similarity(
    previous_window,
    current_window,
    embeddings,
):
    previous_index = previous_window.get(
        "embedding_index"
    )

    current_index = current_window.get(
        "embedding_index"
    )

    if (
        previous_index is None
        or current_index is None
    ):
        return None

    similarity = float(
        cosine_similarity(
            embeddings[previous_index],
            embeddings[current_index],
        )
    )

    if not math.isfinite(similarity):
        raise ValueError(
            "Invalid semantic similarity."
        )

    return max(
        -1.0,
        min(1.0, similarity),
    )


def process_prepared_segment(
    prepared_segment,
    embeddings,
):
    settings = get_settings()

    structural_segment = (
        prepared_segment[
            "structural_segment"
        ]
    )

    atomic_units = prepared_segment[
        "atomic_units"
    ]

    skip_reason = prepared_segment[
        "skip_reason"
    ]

    if skip_reason is not None:
        return [
            create_semantic_segment(
                structural_segment=(
                    structural_segment
                ),

                units=atomic_units,

                segment_index=1,

                boundary_reason=skip_reason,
            )
        ]

    windows = prepared_segment[
        "windows"
    ]

    semantic_segments = []

    current_units = list(
        windows[0]["units"]
    )

    for index in range(
        1,
        len(windows),
    ):
        previous_window = windows[
            index - 1
        ]

        current_window = windows[
            index
        ]

        similarity = (
            get_window_similarity(
                previous_window,
                current_window,
                embeddings,
            )
        )

        current_tokens = count_tokens(
            join_units(
                current_units
            )
        )

        remaining_units = [
            unit
            for window in windows[index:]
            for unit in window["units"]
        ]

        remaining_tokens = count_tokens(
            join_units(
                remaining_units
            )
        )

        boundary_allowed = (
            can_split_between(
                current_units[-1],
                current_window["units"][0],
            )
        )

        semantic_boundary = (
            similarity is not None
            and similarity
            < settings.chunk_semantic_threshold
        )

        sufficient_current_content = (
            current_tokens
            >= settings.chunk_min_tokens
        )

        sufficient_remaining_content = (
            remaining_tokens
            >= settings.chunk_min_tokens
        )

        should_split = (
            semantic_boundary
            and boundary_allowed
            and sufficient_current_content
            and sufficient_remaining_content
        )

        if should_split:
            semantic_segments.append(
                create_semantic_segment(
                    structural_segment=(
                        structural_segment
                    ),

                    units=current_units,

                    segment_index=(
                        len(semantic_segments)
                        + 1
                    ),

                    boundary_reason=(
                        "semantic_boundary"
                    ),

                    boundary_similarity=(
                        similarity
                    ),
                )
            )

            current_units = list(
                current_window["units"]
            )

        else:
            current_units.extend(
                current_window["units"]
            )

    if current_units:
        semantic_segments.append(
            create_semantic_segment(
                structural_segment=(
                    structural_segment
                ),

                units=current_units,

                segment_index=(
                    len(semantic_segments)
                    + 1
                ),

                boundary_reason=(
                    "structural_boundary"
                ),
            )
        )

    return semantic_segments


def validate_semantic_segments(
    prepared_segments,
    semantic_segments,
):
    errors = []

    expected_units = [
        unit
        for prepared in prepared_segments
        for unit in prepared["atomic_units"]
    ]

    actual_units = [
        unit
        for segment in semantic_segments
        for unit in segment["units"]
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
        expected_counts
        - actual_counts
    )

    unexpected_units = (
        actual_counts
        - expected_counts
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

    if len(expected_ids) != len(
        set(expected_ids)
    ):
        errors.append(
            "duplicate_atomic_unit_ids"
        )

    for expected, actual in zip(
        expected_units,
        actual_units,
    ):
        if (
            expected["text"]
            != actual["text"]
        ):
            errors.append(
                "atomic_unit_text_modified"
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

    for segment in semantic_segments:
        units = segment["units"]

        if not units:
            errors.append(
                "empty_semantic_segment"
            )

            continue

        root_sections = {
            unit.get("root_section_id")
            for unit in units
        }

        if len(root_sections) != 1:
            errors.append(
                "incompatible_root_sections"
            )

        if segment["segment_type"] == "table":
            if any(
                unit.get("content_type")
                != "table"
                for unit in units
            ):
                errors.append(
                    "non_table_content_in_table_segment"
                )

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

        "total_errors": len(errors),

        "errors": errors,
    }


def segment_semantically(
    structural_segments,
):
    settings = get_settings()

    start_time = perf_counter()

    logger.info(
        "semantic_segmentation_started",

        total_structural_segments=len(
            structural_segments
        ),

        embedding_model=(
            settings.embedding_model
        ),

        semantic_threshold=(
            settings.chunk_semantic_threshold
        ),

        version=(
            SEMANTIC_SEGMENTATION_VERSION
        ),
    )

    preparation_start = perf_counter()

    (
        prepared_segments,
        embedding_texts,
        statistics,
    ) = prepare_semantic_segments(
        structural_segments
    )

    preparation_time_ms = (
        perf_counter()
        - preparation_start
    ) * 1000

    embedding_start = perf_counter()

    embeddings = []

    if embedding_texts:
        embeddings = generate_embeddings(
            embedding_texts,
            task="clustering",
        )

    if len(embeddings) != len(
        embedding_texts
    ):
        raise ValueError(
            "Embedding count does not match "
            "semantic window count."
        )

    embedding_time_ms = (
        perf_counter()
        - embedding_start
    ) * 1000

    segmentation_start = perf_counter()

    semantic_segments = []

    for prepared_segment in prepared_segments:
        semantic_segments.extend(
            process_prepared_segment(
                prepared_segment,
                embeddings,
            )
        )

    segmentation_time_ms = (
        perf_counter()
        - segmentation_start
    ) * 1000

    validation = validate_semantic_segments(
        prepared_segments,
        semantic_segments,
    )

    if not validation["is_valid"]:
        logger.error(
            "semantic_segmentation_validation_failed",

            errors=validation[
                "errors"
            ],
        )

        raise ValueError(
            "Semantic segmentation "
            "validation failed."
        )

    boundary_distribution = Counter(
        segment["boundary_reason"]
        for segment in semantic_segments
    )

    total_processing_time_ms = (
        perf_counter()
        - start_time
    ) * 1000

    logger.info(
        "semantic_segmentation_completed",

        total_structural_segments=len(
            structural_segments
        ),

        total_semantic_segments=len(
            semantic_segments
        ),

        total_atomic_units=statistics[
            "total_atomic_units"
        ],

        embedding_inputs=len(
            embedding_texts
        ),

        skipped_segments=statistics[
            "segments_skipped"
        ],

        segments_requiring_embeddings=(
            statistics[
                "segments_requiring_embeddings"
            ]
        ),

        skip_statistics=dict(
            statistics
        ),

        boundary_distribution=dict(
            boundary_distribution
        ),

        preparation_time_ms=round(
            preparation_time_ms,
            2,
        ),

        embedding_time_ms=round(
            embedding_time_ms,
            2,
        ),

        segmentation_time_ms=round(
            segmentation_time_ms,
            2,
        ),

        total_processing_time_ms=round(
            total_processing_time_ms,
            2,
        ),

        missing_atomic_units=validation[
            "missing_atomic_units"
        ],

        unexpected_atomic_units=validation[
            "unexpected_atomic_units"
        ],

        validation_passed=True,
    )

    return semantic_segments
