
import math
import re
import unicodedata

from collections import Counter, defaultdict
from difflib import SequenceMatcher

import structlog

logger = structlog.get_logger(__name__)


CLEANING_VERSION = "2.0"

MINIMUM_REPEATED_PAGES = 3
REPEATED_PAGE_RATIO = 0.30

FUZZY_SIMILARITY_THRESHOLD = 0.88
MINIMUM_FUZZY_CHARACTERS = 25

HEADER_REGION_RATIO = 0.08
FOOTER_REGION_RATIO = 0.08

DUPLICATE_IOU_THRESHOLD = 0.80
TABLE_CONTAINMENT_THRESHOLD = 0.95


PAGE_NUMBER_PATTERN = re.compile(
    r"^\s*(?:page\s+)?"
    r"\d+"
    r"(?:\s*(?:of|/)\s*\d+)?"
    r"\s*$",
    re.IGNORECASE,
)

PAGE_REFERENCE_PATTERN = re.compile(
    r"\b(?:page|p\.)\s*\d+"
    r"(?:\s*(?:of|/)\s*\d+)?\b",
    re.IGNORECASE,
)


def get_page_blocks(page):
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
    metadata = item.get("metadata", item)

    bounding_box = (
        metadata.get("normalized_bounding_box")
        or metadata.get("bounding_box")
    )

    if (
        not isinstance(
            bounding_box,
            (list, tuple),
        )
        or len(bounding_box) != 4
    ):
        return None

    try:
        coordinates = [
            float(value)
            for value in bounding_box
        ]

    except (TypeError, ValueError):
        return None

    if not all(
        math.isfinite(value)
        for value in coordinates
    ):
        return None

    x0, y0, x1, y1 = coordinates

    if x1 <= x0 or y1 <= y0:
        return None

    return coordinates


def calculate_box_area(box):
    if box is None:
        return 0.0

    return (
        max(0.0, box[2] - box[0])
        * max(0.0, box[3] - box[1])
    )


def calculate_intersection_area(
    first_box,
    second_box,
):
    if first_box is None or second_box is None:
        return 0.0

    width = max(
        0.0,
        min(first_box[2], second_box[2])
        - max(first_box[0], second_box[0]),
    )

    height = max(
        0.0,
        min(first_box[3], second_box[3])
        - max(first_box[1], second_box[1]),
    )

    return width * height


def calculate_iou(
    first_box,
    second_box,
):
    intersection = (
        calculate_intersection_area(
            first_box,
            second_box,
        )
    )

    union = (
        calculate_box_area(first_box)
        + calculate_box_area(second_box)
        - intersection
    )

    if union <= 0:
        return 0.0

    return intersection / union


def calculate_containment(
    inner_box,
    outer_box,
):
    inner_area = calculate_box_area(
        inner_box
    )

    if inner_area <= 0:
        return 0.0

    intersection = (
        calculate_intersection_area(
            inner_box,
            outer_box,
        )
    )

    return intersection / inner_area


def normalize_for_comparison(text):
    text = unicodedata.normalize(
        "NFKC",
        text or "",
    )

    text = text.casefold()

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def create_marginal_fingerprint(text):
    text = normalize_for_comparison(text)

    text = PAGE_REFERENCE_PATTERN.sub(
        " page_number ",
        text,
    )

    text = re.sub(
        r"[^\w\s]",
        " ",
        text,
        flags=re.UNICODE,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def get_page_height(page):
    dimensions = page.get(
        "dimensions",
        {},
    )

    height = dimensions.get(
        "height_points"
    )

    if not height:
        height = dimensions.get(
            "height"
        )

    if (
        isinstance(height, (int, float))
        and height > 0
    ):
        return float(height)

    return None


def identify_marginal_region(
    block,
    page,
):
    bounding_box = get_bounding_box(
        block
    )

    page_height = get_page_height(
        page
    )

    if (
        bounding_box is None
        or page_height is None
    ):
        return None

    _, y0, _, y1 = bounding_box

    header_boundary = (
        page_height
        * HEADER_REGION_RATIO
    )

    footer_boundary = (
        page_height
        * (1 - FOOTER_REGION_RATIO)
    )

    if y1 <= header_boundary:
        return "header"

    if y0 >= footer_boundary:
        return "footer"

    return None


def is_standalone_page_number(text):
    return bool(
        PAGE_NUMBER_PATTERN.fullmatch(
            text.strip()
        )
    )


def mark_excluded(
    block,
    reason,
    details=None,
):
    metadata = block.setdefault(
        "metadata",
        {},
    )

    metadata.update({
        "excluded_from_indexing": True,
        "exclusion_reason": reason,
        "exclusion_details": details or {},
        "cleaning_version": CLEANING_VERSION,
    })


def mark_retained(block):
    metadata = block.setdefault(
        "metadata",
        {},
    )

    metadata.update({
        "excluded_from_indexing": False,
        "exclusion_reason": None,
        "exclusion_details": {},
        "cleaning_version": CLEANING_VERSION,
    })


def reset_cleaning_metadata(pages):
    resettable_reasons = {
        "empty_text",
        "standalone_page_number",
        "page_number",
        "repeated_header_footer",
        "repeated_headers_footers",
        "fuzzy_repeated_header_footer",
        "duplicate_block",
        "duplicate_text",
        "duplicate_text_block",
        "redundant_table_text",
    }

    for page in pages:
        for block in get_page_blocks(page):
            metadata = block.setdefault(
                "metadata",
                {},
            )

            reason = metadata.get(
                "exclusion_reason"
            )

            if (
                metadata.get(
                    "excluded_from_indexing"
                )
                and reason not in resettable_reasons
                and metadata.get(
                    "cleaning_version"
                ) != CLEANING_VERSION
            ):
                # Preserve exclusions created by
                # other processing stages.
                continue

            mark_retained(block)


def collect_marginal_candidates(pages):
    candidates = []

    for page in pages:
        page_number = page["page_number"]

        for block in get_page_blocks(page):
            metadata = block.get(
                "metadata",
                {},
            )

            if metadata.get(
                "excluded_from_indexing"
            ):
                continue

            region = identify_marginal_region(
                block,
                page,
            )

            if region is None:
                continue

            text = get_block_text(block)

            fingerprint = (
                create_marginal_fingerprint(
                    text
                )
            )

            if not fingerprint:
                continue

            candidates.append({
                "page_number": page_number,
                "region": region,
                "fingerprint": fingerprint,
                "block": block,
            })

    return candidates


def calculate_text_similarity(
    first_text,
    second_text,
):
    if first_text == second_text:
        return 1.0

    if not first_text or not second_text:
        return 0.0

    length_ratio = (
        min(len(first_text), len(second_text))
        / max(len(first_text), len(second_text))
    )

    if length_ratio < 0.75:
        return 0.0

    return SequenceMatcher(
        None,
        first_text,
        second_text,
        autojunk=False,
    ).ratio()


def group_marginal_candidates(candidates):
    exact_groups = defaultdict(list)

    for candidate in candidates:
        key = (
            candidate["region"],
            candidate["fingerprint"],
        )

        exact_groups[key].append(candidate)

    groups = []

    sorted_groups = sorted(
        exact_groups.items(),
        key=lambda item: len({
            candidate["page_number"]
            for candidate in item[1]
        }),
        reverse=True,
    )

    for key, members in sorted_groups:
        region, fingerprint = key

        matched_group = None
        best_similarity = 0.0

        if (
            len(fingerprint)
            >= MINIMUM_FUZZY_CHARACTERS
        ):
            for group in groups:
                if group["region"] != region:
                    continue

                representative = group[
                    "representative"
                ]

                if (
                    len(representative)
                    < MINIMUM_FUZZY_CHARACTERS
                ):
                    continue

                similarity = (
                    calculate_text_similarity(
                        fingerprint,
                        representative,
                    )
                )

                if (
                    similarity
                    >= FUZZY_SIMILARITY_THRESHOLD
                    and similarity > best_similarity
                ):
                    matched_group = group
                    best_similarity = similarity

        if matched_group is None:
            groups.append({
                "region": region,
                "representative": fingerprint,
                "members": list(members),
                "fingerprints": {
                    fingerprint
                },
            })

        else:
            matched_group["members"].extend(
                members
            )

            matched_group["fingerprints"].add(
                fingerprint
            )

    return groups


def remove_empty_blocks(pages):
    removed_count = 0

    for page in pages:
        for block in get_page_blocks(page):
            metadata = block.get(
                "metadata",
                {},
            )

            if metadata.get(
                "excluded_from_indexing"
            ):
                continue

            if not get_block_text(block).strip():
                mark_excluded(
                    block,
                    "empty_text",
                )

                removed_count += 1

    return removed_count


def remove_standalone_page_numbers(pages):
    removed_count = 0

    for page in pages:
        for block in get_page_blocks(page):
            metadata = block.get(
                "metadata",
                {},
            )

            if metadata.get(
                "excluded_from_indexing"
            ):
                continue

            region = identify_marginal_region(
                block,
                page,
            )

            if region is None:
                continue

            text = get_block_text(block)

            if is_standalone_page_number(text):
                mark_excluded(
                    block,
                    "standalone_page_number",
                    {
                        "region": region,
                        "page_number": page[
                            "page_number"
                        ],
                    },
                )

                removed_count += 1

    return removed_count


def remove_repeated_headers_and_footers(
    pages,
):
    candidates = (
        collect_marginal_candidates(
            pages
        )
    )

    groups = group_marginal_candidates(
        candidates
    )

    minimum_pages = max(
        MINIMUM_REPEATED_PAGES,
        math.ceil(
            len(pages)
            * REPEATED_PAGE_RATIO
        ),
    )

    removed_count = 0
    repeated_groups = 0
    fuzzy_removed_count = 0

    for group in groups:
        unique_pages = {
            candidate["page_number"]
            for candidate in group["members"]
        }

        if len(unique_pages) < minimum_pages:
            continue

        repeated_groups += 1

        representative = group[
            "representative"
        ]

        for candidate in group["members"]:
            block = candidate["block"]

            metadata = block.get(
                "metadata",
                {},
            )

            if metadata.get(
                "excluded_from_indexing"
            ):
                continue

            is_fuzzy_match = (
                candidate["fingerprint"]
                != representative
            )

            reason = (
                "fuzzy_repeated_header_footer"
                if is_fuzzy_match
                else "repeated_header_footer"
            )

            similarity = (
                calculate_text_similarity(
                    candidate["fingerprint"],
                    representative,
                )
            )

            mark_excluded(
                block,
                reason,
                {
                    "region": group["region"],
                    "matched_page_count": len(
                        unique_pages
                    ),
                    "similarity": round(
                        similarity,
                        4,
                    ),
                },
            )

            removed_count += 1

            if is_fuzzy_match:
                fuzzy_removed_count += 1

    return {
        "removed_blocks": removed_count,
        "fuzzy_removed_blocks": (
            fuzzy_removed_count
        ),
        "repeated_groups": repeated_groups,
        "minimum_repeated_pages": (
            minimum_pages
        ),
        "total_candidates": len(
            candidates
        ),
    }


def remove_duplicate_blocks(pages):
    removed_count = 0

    for page in pages:
        retained_by_text = defaultdict(list)

        for block in get_page_blocks(page):
            metadata = block.get(
                "metadata",
                {},
            )

            if metadata.get(
                "excluded_from_indexing"
            ):
                continue

            text = normalize_for_comparison(
                get_block_text(block)
            )

            bounding_box = get_bounding_box(
                block
            )

            if not text or bounding_box is None:
                continue

            duplicate_of = None

            for previous_block in (
                retained_by_text[text]
            ):
                previous_box = (
                    get_bounding_box(
                        previous_block
                    )
                )

                overlap = calculate_iou(
                    bounding_box,
                    previous_box,
                )

                if (
                    overlap
                    >= DUPLICATE_IOU_THRESHOLD
                ):
                    duplicate_of = (
                        previous_block
                    )

                    break

            if duplicate_of is not None:
                mark_excluded(
                    block,
                    "duplicate_text_block",
                    {
                        "duplicate_of_block_id": (
                            duplicate_of.get(
                                "block_id"
                            )
                        ),
                        "page_number": page[
                            "page_number"
                        ],
                    },
                )

                removed_count += 1

            else:
                retained_by_text[text].append(
                    block
                )

    return removed_count


def get_table_rows(table):
    rows = table.get("normalized_rows")

    if rows is None:
        rows = table.get("rows")

    if not isinstance(rows, list):
        return []

    return rows


def build_table_comparison_text(table):
    parts = []

    headers = table.get("headers") or []

    if isinstance(headers, (list, tuple)):
        for header in headers:
            if header is not None:
                parts.append(str(header))

    for row in get_table_rows(table):
        if not isinstance(
            row,
            (list, tuple),
        ):
            continue

        for cell in row:
            if cell is not None:
                parts.append(str(cell))

    return normalize_for_comparison(
        " ".join(parts)
    )


def is_native_table(table):
    return (
        table.get("extraction_method")
        == "native"
    )


def has_complete_table_representation(
    table,
):
    rows = get_table_rows(table)

    if not rows:
        return False

    markdown = table.get("markdown")

    if (
        not isinstance(markdown, str)
        or not markdown.strip()
    ):
        return False

    nonempty_cells = 0

    for row in rows:
        if not isinstance(
            row,
            (list, tuple),
        ):
            continue

        for cell in row:
            if (
                cell is not None
                and str(cell).strip()
            ):
                nonempty_cells += 1

    return nonempty_cells >= 2


def table_preserves_block_text(
    block,
    table,
):
    block_text = normalize_for_comparison(
        get_block_text(block)
    )

    if not block_text:
        return False

    table_text = (
        build_table_comparison_text(
            table
        )
    )

    markdown_text = normalize_for_comparison(
        table.get("markdown") or ""
    )

    if not table_text or not markdown_text:
        return False

    # Require the complete normalized block
    # to appear in the table's extracted rows.
    #
    # Do not use fuzzy matching for table
    # content, because numerical differences
    # may be important.

    if block_text not in table_text:
        return False

    # Verify that the same content is also
    # available in the Markdown representation
    # consumed by the chunking pipeline.

    markdown_without_separators = re.sub(
        r"\|",
        " ",
        markdown_text,
    )

    markdown_without_separators = re.sub(
        r"(?:^|\s):?-{3,}:?(?=\s|$)",
        " ",
        markdown_without_separators,
    )

    markdown_without_separators = re.sub(
        r"\s+",
        " ",
        markdown_without_separators,
    ).strip()

    if block_text not in markdown_without_separators:
        return False

    return True


def remove_redundant_table_text(pages):
    removed_count = 0
    preserved_scanned_tables = 0
    examined_tables = 0

    for page in pages:
        content = page.get(
            "content",
            {},
        )

        tables = content.get("tables") or []

        blocks = get_page_blocks(page)

        for table in tables:
            examined_tables += 1

            if not is_native_table(table):
                # Scanned table extraction may
                # be incomplete. Keep the OCR
                # text as an independent source.
                preserved_scanned_tables += 1
                continue

            if not has_complete_table_representation(
                table
            ):
                continue

            table_box = get_bounding_box(
                table
            )

            if table_box is None:
                continue

            table_id = table.get("table_id")

            if not table_id:
                continue

            redundant_references = []

            for block in blocks:
                metadata = block.get(
                    "metadata",
                    {},
                )

                if metadata.get(
                    "excluded_from_indexing"
                ):
                    continue

                if (
                    metadata.get(
                        "extraction_method"
                    )
                    != "native"
                ):
                    continue

                block_box = get_bounding_box(
                    block
                )

                containment = (
                    calculate_containment(
                        block_box,
                        table_box,
                    )
                )

                if (
                    containment
                    < TABLE_CONTAINMENT_THRESHOLD
                ):
                    continue

                if not table_preserves_block_text(
                    block,
                    table,
                ):
                    continue

                reference = {
                    "block_id": block.get(
                        "block_id"
                    ),
                    "page_number": page[
                        "page_number"
                    ],
                    "line_start": metadata.get(
                        "line_start"
                    ),
                    "line_end": metadata.get(
                        "line_end"
                    ),
                    "bounding_box": block_box,
                }

                redundant_references.append(
                    reference
                )

                mark_excluded(
                    block,
                    "redundant_table_text",
                    {
                        "represented_by_table_id": (
                            table_id
                        ),
                        "containment": round(
                            containment,
                            4,
                        ),
                        "verification_method": (
                            "exact_normalized_text"
                        ),
                    },
                )

                removed_count += 1

            table[
                "redundant_text_source_references"
            ] = redundant_references

            table[
                "redundant_text_block_count"
            ] = len(
                redundant_references
            )

    return {
        "removed_blocks": removed_count,
        "examined_tables": examined_tables,
        "preserved_scanned_tables": (
            preserved_scanned_tables
        ),
    }


def build_cleaned_page_content(page):
    retained_blocks = []
    excluded_blocks = []

    text_parts = []

    exclusion_counts = Counter()

    for block in get_page_blocks(page):
        metadata = block.get(
            "metadata",
            {},
        )

        block_id = block.get("block_id")

        if metadata.get(
            "excluded_from_indexing"
        ):
            excluded_blocks.append(
                block_id
            )

            reason = (
                metadata.get("exclusion_reason")
                or "unspecified"
            )

            exclusion_counts[reason] += 1

            continue

        retained_blocks.append(block_id)

        text = get_block_text(block)

        if text.strip():
            text_parts.append(text)

    cleaned_text = "\n\n".join(
        text_parts
    )

    result = {
        "text": cleaned_text,
        "retained_block_ids": retained_blocks,
        "excluded_block_ids": excluded_blocks,
        "retained_block_count": len(
            retained_blocks
        ),
        "excluded_block_count": len(
            excluded_blocks
        ),
        "character_count": len(
            cleaned_text
        ),
        "word_count": len(
            cleaned_text.split()
        ),
        "exclusion_reason_distribution": dict(
            exclusion_counts
        ),
        "cleaning_version": CLEANING_VERSION,
    }

    page["cleaned_content"] = result

    return result


def validate_cleaning(pages):
    errors = []

    total_blocks = 0
    retained_blocks = 0
    excluded_blocks = 0

    for page in pages:
        page_number = page["page_number"]

        blocks = get_page_blocks(page)

        total_blocks += len(blocks)

        cleaned = page.get(
            "cleaned_content",
            {},
        )

        retained_ids = cleaned.get(
            "retained_block_ids",
            [],
        )

        excluded_ids = cleaned.get(
            "excluded_block_ids",
            [],
        )

        retained_blocks += len(
            retained_ids
        )

        excluded_blocks += len(
            excluded_ids
        )

        original_ids = [
            block.get("block_id")
            for block in blocks
        ]

        if Counter(original_ids) != Counter(
            retained_ids + excluded_ids
        ):
            errors.append({
                "page_number": page_number,
                "error": "block_coverage_mismatch",
            })

        if set(retained_ids).intersection(
            excluded_ids
        ):
            errors.append({
                "page_number": page_number,
                "error": "conflicting_block_status",
            })

        tables = (
            page.get("content", {}).get("tables")
            or []
        )

        table_ids = {
            table.get("table_id")
            for table in tables
        }

        for block in blocks:
            metadata = block.get(
                "metadata",
                {},
            )

            if not metadata.get(
                "excluded_from_indexing"
            ):
                continue

            reason = metadata.get(
                "exclusion_reason"
            )

            if not reason:
                errors.append({
                    "page_number": page_number,
                    "block_id": block.get(
                        "block_id"
                    ),
                    "error": "missing_exclusion_reason",
                })

            if reason == "redundant_table_text":
                details = metadata.get(
                    "exclusion_details",
                    {},
                )

                table_id = details.get(
                    "represented_by_table_id"
                )

                if table_id not in table_ids:
                    errors.append({
                        "page_number": page_number,
                        "block_id": block.get(
                            "block_id"
                        ),
                        "error": "missing_replacement_table",
                    })

    return {
        "is_valid": not errors,
        "total_blocks": total_blocks,
        "retained_blocks": retained_blocks,
        "excluded_blocks": excluded_blocks,
        "total_errors": len(errors),
        "errors": errors,
    }


def clean_document(pages):
    logger.info(
        "document_cleaning_started",
        total_pages=len(pages),
        cleaning_version=CLEANING_VERSION,
    )

    reset_cleaning_metadata(pages)

    empty_blocks = remove_empty_blocks(
        pages
    )

    page_number_blocks = (
        remove_standalone_page_numbers(
            pages
        )
    )

    repeated_marginal_result = (
        remove_repeated_headers_and_footers(
            pages
        )
    )

    duplicate_blocks = (
        remove_duplicate_blocks(
            pages
        )
    )

    table_deduplication_result = (
        remove_redundant_table_text(
            pages
        )
    )

    exclusion_counts = Counter()

    total_cleaned_characters = 0

    for page in pages:
        result = build_cleaned_page_content(
            page
        )

        exclusion_counts.update(
            result[
                "exclusion_reason_distribution"
            ]
        )

        total_cleaned_characters += result[
            "character_count"
        ]

    validation = validate_cleaning(pages)

    if not validation["is_valid"]:
        logger.error(
            "document_cleaning_validation_failed",
            total_errors=validation[
                "total_errors"
            ],
        )

        raise ValueError(
            "Document cleaning validation failed."
        )

    result = {
        "cleaning_version": CLEANING_VERSION,
        "total_pages": len(pages),
        "total_blocks": validation[
            "total_blocks"
        ],
        "retained_blocks": validation[
            "retained_blocks"
        ],
        "excluded_blocks": validation[
            "excluded_blocks"
        ],
        "empty_blocks": empty_blocks,
        "page_number_blocks": (
            page_number_blocks
        ),
        "duplicate_blocks": duplicate_blocks,
        "repeated_header_footer_blocks": (
            repeated_marginal_result[
                "removed_blocks"
            ]
        ),
        "fuzzy_header_footer_blocks": (
            repeated_marginal_result[
                "fuzzy_removed_blocks"
            ]
        ),
        "redundant_table_text_blocks": (
            table_deduplication_result[
                "removed_blocks"
            ]
        ),
        "total_cleaned_characters": (
            total_cleaned_characters
        ),
        "exclusion_reason_distribution": dict(
            exclusion_counts
        ),
        "repeated_marginal_analysis": (
            repeated_marginal_result
        ),
        "table_deduplication": (
            table_deduplication_result
        ),
        "validation": validation,
    }

    logger.info(
        "document_cleaning_completed",
        total_blocks=result["total_blocks"],
        retained_blocks=result[
            "retained_blocks"
        ],
        excluded_blocks=result[
            "excluded_blocks"
        ],
        exclusion_reasons=dict(
            exclusion_counts
        ),
    )

    return result


def clean_document_content(pages):
    return clean_document(pages)
