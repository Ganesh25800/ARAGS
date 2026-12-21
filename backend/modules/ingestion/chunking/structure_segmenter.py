
from collections import Counter

import structlog


logger = structlog.get_logger(__name__)

STRUCTURE_SEGMENTATION_VERSION = "2.0"

OCR_PAGE_TYPES = {
    "likely_scanned",
    "scanned",
    "scanned_pdf",
}

FRONT_MATTER_TYPES = {
    "document_title",
    "document_metadata",
}


def get_page_content_blocks(page):
    content = page.get("content", {})

    blocks = []

    for extraction_type in (
        "native_text",
        "ocr_text",
    ):
        extraction = (
            content.get(extraction_type)
            or {}
        )

        blocks.extend(
            extraction.get("content_blocks", [])
        )

    return sorted(
        blocks,
        key=lambda block: (
            block.get("metadata", {}).get(
                "reading_order"
            )
            or 0
        ),
    )


def get_block_text(block):
    normalized_text = block.get(
        "normalized_text"
    )

    if normalized_text is not None:
        return normalized_text

    return block.get("text") or ""


def get_bounding_box(item):
    metadata = item.get(
        "metadata",
        item,
    )

    return (
        metadata.get(
            "normalized_bounding_box"
        )
        or metadata.get("bounding_box")
    )


def is_scanned_page(page):
    if page.get("page_type") in OCR_PAGE_TYPES:
        return True

    treatments = page.get(
        "recommended_treatments",
        [],
    )

    return "full_page_ocr" in treatments


def get_page_language(page):
    language_analysis = (
        page.get("language_analysis")
        or {}
    )

    return language_analysis.get(
        "primary_language"
    )


def resolve_section_context(
    metadata,
    page,
):
    page_number = page["page_number"]

    section_id = metadata.get(
        "section_id"
    )

    root_section_id = metadata.get(
        "root_section_id"
    )

    parent_section_id = metadata.get(
        "parent_section_id"
    )

    heading_path = list(
        metadata.get("heading_path")
        or []
    )

    content_type = metadata.get(
        "content_type"
    )

    if is_scanned_page(page):
        # OCR pages currently have unreliable
        # heading reconstruction.
        #
        # Prevent unrelated scanned pages from
        # inheriting the last native section.

        return {
            "section_id": (
                f"ocr_page_{page_number}"
            ),
            "root_section_id": (
                f"ocr_page_{page_number}"
            ),
            "parent_section_id": None,
            "heading_path": [],
            "context_type": "ocr_page",
            "section_inferred": True,
        }

    if (
        page_number == 1
        and (
            section_id is None
            or content_type
            in FRONT_MATTER_TYPES
        )
    ):
        return {
            "section_id": "document_front_matter",
            "root_section_id": (
                "document_front_matter"
            ),
            "parent_section_id": None,
            "heading_path": [],
            "context_type": "front_matter",
            "section_inferred": True,
        }

    if section_id is None:
        return {
            "section_id": (
                f"unsectioned_page_{page_number}"
            ),
            "root_section_id": (
                f"unsectioned_page_{page_number}"
            ),
            "parent_section_id": None,
            "heading_path": [],
            "context_type": "unsectioned",
            "section_inferred": True,
        }

    return {
        "section_id": section_id,
        "root_section_id": (
            root_section_id
            or section_id
        ),
        "parent_section_id": (
            parent_section_id
        ),
        "heading_path": heading_path,
        "context_type": "document_section",
        "section_inferred": False,
    }


def create_text_unit(
    block,
    page,
):
    metadata = block.get(
        "metadata",
        {},
    )

    if metadata.get(
        "excluded_from_indexing"
    ):
        return None

    text = get_block_text(block)

    if not text.strip():
        return None

    block_id = block.get("block_id")

    if not block_id:
        raise ValueError(
            "Text block is missing block_id."
        )

    context = resolve_section_context(
        metadata,
        page,
    )

    content_type = metadata.get(
        "content_type",
        "paragraph",
    )

    return {
        "unit_id": block_id,
        "text": text,

        "section_id": context[
            "section_id"
        ],

        "root_section_id": context[
            "root_section_id"
        ],

        "parent_section_id": context[
            "parent_section_id"
        ],

        "heading_path": context[
            "heading_path"
        ],

        "context_type": context[
            "context_type"
        ],

        "section_inferred": context[
            "section_inferred"
        ],

        "heading_level": metadata.get(
            "heading_level"
        ),

        "content_type": content_type,

        "language": (
            metadata.get("language")
            or get_page_language(page)
        ),

        "extraction_method": metadata.get(
            "extraction_method"
        ),

        "ocr_confidence": metadata.get(
            "ocr_confidence"
        ),

        "source_reference": {
            "page_number": page[
                "page_number"
            ],

            "block_id": block_id,

            "line_start": metadata.get(
                "line_start"
            ),

            "line_end": metadata.get(
                "line_end"
            ),

            "bounding_box": (
                get_bounding_box(block)
            ),

            "source_char_start": 0,

            "source_char_end": len(text),

            "source_type": "text_block",

            "original_section_id": (
                metadata.get("section_id")
            ),

            "original_heading_path": list(
                metadata.get("heading_path")
                or []
            ),
        },
    }


def serialize_table(table):
    markdown = table.get(
        "markdown"
    )

    if (
        isinstance(markdown, str)
        and markdown.strip()
    ):
        return markdown

    rows = table.get(
        "normalized_rows"
    )

    if rows is None:
        rows = table.get(
            "rows"
        )

    if not isinstance(rows, list):
        return ""

    lines = []

    for row in rows:
        if not isinstance(
            row,
            (list, tuple),
        ):
            continue

        cells = [
            str(cell)
            if cell is not None
            else ""
            for cell in row
        ]

        lines.append(
            " | ".join(cells)
        )

    return "\n".join(lines)


def create_table_unit(
    table,
    page,
):
    text = serialize_table(
        table
    )

    if not text.strip():
        return None

    table_id = table.get(
        "table_id"
    )

    if not table_id:
        raise ValueError(
            "Structured table is missing table_id."
        )

    context = resolve_section_context(
        table,
        page,
    )

    extraction_method = (
        "ocr"
        if table.get("extraction_method")
        == "scanned_grid"
        else "native"
    )

    return {
        "unit_id": table_id,
        "text": text,

        "section_id": context[
            "section_id"
        ],

        "root_section_id": context[
            "root_section_id"
        ],

        "parent_section_id": context[
            "parent_section_id"
        ],

        "heading_path": context[
            "heading_path"
        ],

        "context_type": context[
            "context_type"
        ],

        "section_inferred": context[
            "section_inferred"
        ],

        "heading_level": None,

        "content_type": "table",

        "language": get_page_language(
            page
        ),

        "extraction_method": (
            extraction_method
        ),

        "ocr_confidence": table.get(
            "ocr_confidence"
        ),

        "source_reference": {
            "page_number": page[
                "page_number"
            ],

            "table_id": table_id,

            "block_id": None,

            "line_start": None,

            "line_end": None,

            "bounding_box": (
                get_bounding_box(table)
            ),

            "source_char_start": 0,

            "source_char_end": len(text),

            "source_type": "table",

            "quality_status": table.get(
                "quality_status",
                "unverified",
            ),

            "redundant_text_source_references": (
                table.get(
                    "redundant_text_source_references",
                    [],
                )
            ),

            "original_section_id": (
                table.get("section_id")
            ),

            "original_heading_path": list(
                table.get("heading_path")
                or []
            ),
        },
    }


def get_unit_vertical_position(unit):
    bounding_box = (
        unit.get("source_reference", {})
        .get("bounding_box")
    )

    if (
        not bounding_box
        or len(bounding_box) != 4
    ):
        return None

    return bounding_box[1]


def insert_table_units(
    text_units,
    table_units,
):
    ordered_units = list(
        text_units
    )

    sorted_tables = sorted(
        table_units,
        key=lambda unit: (
            get_unit_vertical_position(unit)
            if get_unit_vertical_position(unit)
            is not None
            else float("inf")
        ),
    )

    for table_unit in sorted_tables:
        table_position = (
            get_unit_vertical_position(
                table_unit
            )
        )

        if table_position is None:
            ordered_units.append(
                table_unit
            )

            continue

        insertion_index = len(
            ordered_units
        )

        for index, existing_unit in enumerate(
            ordered_units
        ):
            existing_position = (
                get_unit_vertical_position(
                    existing_unit
                )
            )

            if (
                existing_position is not None
                and existing_position
                > table_position
            ):
                insertion_index = index
                break

        ordered_units.insert(
            insertion_index,
            table_unit,
        )

    return ordered_units


def create_page_units(page):
    text_units = []
    table_units = []

    for block in get_page_content_blocks(
        page
    ):
        unit = create_text_unit(
            block,
            page,
        )

        if unit is not None:
            text_units.append(unit)

    tables = (
        page.get("content", {}).get("tables")
        or []
    )

    for table in tables:
        unit = create_table_unit(
            table,
            page,
        )

        if unit is not None:
            table_units.append(unit)

    return insert_table_units(
        text_units,
        table_units,
    )


def get_section_key(unit):
    return (
        unit.get("root_section_id"),
        unit.get("context_type"),
    )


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

    common_path = list(
        paths[0]
    )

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


def get_unique_section_ids(units):
    section_ids = []

    seen = set()

    for unit in units:
        section_id = unit.get(
            "section_id"
        )

        if (
            section_id is not None
            and section_id not in seen
        ):
            seen.add(section_id)

            section_ids.append(
                section_id
            )

    return section_ids


def get_unique_heading_paths(units):
    heading_paths = []

    seen = set()

    for unit in units:
        path = tuple(
            unit.get("heading_path")
            or []
        )

        if path and path not in seen:
            seen.add(path)

            heading_paths.append(
                list(path)
            )

    return heading_paths


def get_dominant_language(units):
    language_counts = Counter()

    for unit in units:
        language = unit.get(
            "language"
        )

        if language:
            language_counts[
                language
            ] += len(
                unit.get("text", "")
            )

    if not language_counts:
        return None

    return language_counts.most_common(
        1
    )[0][0]


def create_structural_segment(
    units,
    segment_index,
    segment_type,
    boundary_reason,
):
    if not units:
        raise ValueError(
            "Cannot create an empty structural segment."
        )

    first_unit = units[0]

    section_ids = (
        get_unique_section_ids(
            units
        )
    )

    heading_path = (
        get_common_heading_path(
            units
        )
    )

    heading_paths = (
        get_unique_heading_paths(
            units
        )
    )

    root_section_id = first_unit.get(
        "root_section_id"
    )

    if len(section_ids) == 1:
        section_id = section_ids[0]

    else:
        section_id = root_section_id

    page_numbers = sorted({
        unit["source_reference"][
            "page_number"
        ]
        for unit in units
    })

    content_type_distribution = Counter(
        unit.get(
            "content_type",
            "unknown",
        )
        for unit in units
    )

    return {
        "segment_id": (
            f"segment_{segment_index}"
        ),

        "segment_type": segment_type,

        "section_key": (
            root_section_id,
            tuple(heading_path),
        ),

        "section_id": section_id,

        "root_section_id": (
            root_section_id
        ),

        "section_ids": section_ids,

        "heading_path": heading_path,

        "heading_paths": heading_paths,

        "context_type": first_unit.get(
            "context_type"
        ),

        "language": get_dominant_language(
            units
        ),

        "page_numbers": page_numbers,

        "page_start": page_numbers[0],

        "page_end": page_numbers[-1],

        "boundary_reason": (
            boundary_reason
        ),

        "content_type_distribution": dict(
            content_type_distribution
        ),

        "unit_count": len(units),

        "character_count": sum(
            len(unit["text"])
            for unit in units
        ),

        "units": list(units),

        "segmentation_version": (
            STRUCTURE_SEGMENTATION_VERSION
        ),
    }


def validate_structural_segments(
    expected_units,
    structural_segments,
):
    actual_units = []

    errors = []

    for segment in structural_segments:
        units = segment.get(
            "units",
            [],
        )

        if not units:
            errors.append(
                "empty_structural_segment"
            )

            continue

        actual_units.extend(
            units
        )

        if segment["segment_type"] == "table":
            if len(units) != 1:
                errors.append(
                    "table_segment_contains_multiple_units"
                )

            if units[0]["content_type"] != "table":
                errors.append(
                    "invalid_table_segment"
                )

        else:
            section_keys = {
                get_section_key(unit)
                for unit in units
            }

            if len(section_keys) != 1:
                errors.append(
                    "incompatible_root_sections"
                )

            if any(
                unit["content_type"] == "table"
                for unit in units
            ):
                errors.append(
                    "table_inside_text_segment"
                )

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
            "missing_source_units"
        )

    if unexpected_units:
        errors.append(
            "unexpected_source_units"
        )

    if expected_ids != actual_ids:
        errors.append(
            "source_unit_order_mismatch"
        )

    if len(expected_ids) != len(
        set(expected_ids)
    ):
        errors.append(
            "duplicate_source_unit_ids"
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

    return {
        "is_valid": not errors,

        "expected_units": len(
            expected_units
        ),

        "actual_units": len(
            actual_units
        ),

        "missing_units": sum(
            missing_units.values()
        ),

        "unexpected_units": sum(
            unexpected_units.values()
        ),

        "total_errors": len(errors),

        "errors": errors,
    }


def segment_document_structure(document):
    pages = document.get(
        "pages",
        [],
    )

    logger.info(
        "structure_segmentation_started",
        total_pages=len(pages),
        version=STRUCTURE_SEGMENTATION_VERSION,
    )

    ordered_pages = sorted(
        pages,
        key=lambda page: page["page_number"],
    )

    all_units = []

    for page in ordered_pages:
        all_units.extend(
            create_page_units(page)
        )

    structural_segments = []

    current_units = []

    current_section_key = None

    def flush_current_segment(
        boundary_reason,
    ):
        nonlocal current_units
        nonlocal current_section_key

        if not current_units:
            return

        segment = create_structural_segment(
            units=current_units,

            segment_index=(
                len(structural_segments)
                + 1
            ),

            segment_type="text",

            boundary_reason=boundary_reason,
        )

        structural_segments.append(
            segment
        )

        current_units = []

        current_section_key = None

    for unit in all_units:
        content_type = unit.get(
            "content_type"
        )

        if content_type == "table":
            # Tables remain independent
            # structural segments.

            flush_current_segment(
                "table_boundary"
            )

            segment = create_structural_segment(
                units=[unit],

                segment_index=(
                    len(structural_segments)
                    + 1
                ),

                segment_type="table",

                boundary_reason=(
                    "independent_table"
                ),
            )

            structural_segments.append(
                segment
            )

            continue

        section_key = get_section_key(
            unit
        )

        if not current_units:
            current_units = [unit]

            current_section_key = (
                section_key
            )

            continue

        if section_key != current_section_key:
            flush_current_segment(
                "root_section_boundary"
            )

            current_units = [unit]

            current_section_key = (
                section_key
            )

            continue

        # Subheadings, paragraphs, lists,
        # questions and answers within the
        # same root section remain together.
        #
        # Semantic segmentation will decide
        # whether further splitting is needed.

        current_units.append(unit)

    flush_current_segment(
        "end_of_document"
    )

    validation = (
        validate_structural_segments(
            expected_units=all_units,

            structural_segments=(
                structural_segments
            ),
        )
    )

    if not validation["is_valid"]:
        logger.error(
            "structure_segmentation_validation_failed",
            errors=validation["errors"],
        )

        raise ValueError(
            "Structural segmentation validation failed."
        )

    segment_type_distribution = Counter(
        segment["segment_type"]
        for segment in structural_segments
    )

    context_type_distribution = Counter(
        segment["context_type"]
        for segment in structural_segments
    )

    cross_page_segments = sum(
        len(segment["page_numbers"]) > 1
        for segment in structural_segments
    )

    logger.info(
        "structure_segmentation_completed",

        total_source_units=len(
            all_units
        ),

        total_segments=len(
            structural_segments
        ),

        segment_type_distribution=dict(
            segment_type_distribution
        ),

        context_type_distribution=dict(
            context_type_distribution
        ),

        cross_page_segments=(
            cross_page_segments
        ),

        missing_source_units=validation[
            "missing_units"
        ],

        unexpected_source_units=validation[
            "unexpected_units"
        ],

        validation_passed=True,
    )

    return structural_segments
