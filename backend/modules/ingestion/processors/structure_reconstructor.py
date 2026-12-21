
import re
from collections import Counter
from statistics import median

import structlog

logger = structlog.get_logger(__name__)


NUMBERED_HEADING_PATTERN = re.compile(
    r"^((?:\d+|[A-Z])(?:\.\d+)*)(?:[.)])?\s+\S"
)

APPENDIX_PATTERN = re.compile(
    r"^appendix\s+[A-Z0-9]+\b",
    re.IGNORECASE,
)

LIST_PATTERN = re.compile(
    r"^\s*(?:[•▪◦–-]|\d+[.)]|[a-z][.)])\s+"
)

QUESTION_PATTERN = re.compile(
    r"^\s*(?:Q|Question)\s*:",
    re.IGNORECASE,
)

ANSWER_PATTERN = re.compile(
    r"^\s*(?:A|Answer)\s*:",
    re.IGNORECASE,
)

MAX_HEADING_CHARACTERS = 180
MAX_HEADING_WORDS = 25
MAX_HEADING_LEVEL = 6
TABLE_CONTAINMENT_THRESHOLD = 0.85


def get_page_blocks(page):
    content = page.get("content", {})
    blocks = []

    for extraction_type in ("native_text", "ocr_text"):
        extraction = content.get(extraction_type) or {}

        blocks.extend(
            extraction.get("content_blocks", [])
        )

    return sorted(
        blocks,
        key=lambda block: (
            block.get("metadata", {}).get("reading_order")
            or 0
        ),
    )


def get_block_text(block):
    return (
        block.get("normalized_text")
        or block.get("text")
        or ""
    ).strip()


def get_bounding_box(item):
    metadata = item.get("metadata", item)

    bounding_box = (
        metadata.get("normalized_bounding_box")
        or metadata.get("bounding_box")
    )

    if not bounding_box or len(bounding_box) != 4:
        return None

    return bounding_box


def calculate_containment(inner_box, outer_box):
    if inner_box is None or outer_box is None:
        return 0.0

    inner_area = (
        max(0, inner_box[2] - inner_box[0])
        * max(0, inner_box[3] - inner_box[1])
    )

    if inner_area == 0:
        return 0.0

    intersection_width = max(
        0,
        min(inner_box[2], outer_box[2])
        - max(inner_box[0], outer_box[0]),
    )

    intersection_height = max(
        0,
        min(inner_box[3], outer_box[3])
        - max(inner_box[1], outer_box[1]),
    )

    intersection_area = (
        intersection_width * intersection_height
    )

    return intersection_area / inner_area


def get_block_font_sizes(block):
    font_sizes = []

    for line in block.get("lines", []):
        for span in line.get("spans", []):
            font_size = span.get("font_size")

            if (
                isinstance(font_size, (int, float))
                and font_size > 0
            ):
                font_sizes.append(float(font_size))

    return font_sizes


def get_block_font_size(block):
    font_sizes = get_block_font_sizes(block)

    return median(font_sizes) if font_sizes else None


def calculate_bold_ratio(block):
    total_characters = 0
    bold_characters = 0

    for line in block.get("lines", []):
        for span in line.get("spans", []):
            text = span.get("text") or ""
            character_count = len(text)

            total_characters += character_count

            if span.get("is_bold"):
                bold_characters += character_count

    if total_characters == 0:
        return 0.0

    return bold_characters / total_characters


def estimate_body_font_size(pages):
    font_counts = Counter()

    for page in pages:
        for block in get_page_blocks(page):
            metadata = block.get("metadata", {})

            if metadata.get("excluded_from_indexing"):
                continue

            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    size = span.get("font_size")
                    text = span.get("text") or ""

                    if (
                        isinstance(size, (int, float))
                        and size > 0
                        and text.strip()
                    ):
                        rounded_size = round(float(size), 1)

                        font_counts[rounded_size] += len(text)

    if not font_counts:
        return None

    return font_counts.most_common(1)[0][0]


def get_marginal_block_ids(page):
    layout = (
        page.get("content", {}).get("visual_layout")
        or {}
    )

    marginal_ids = set()

    for key in (
        "header_candidates",
        "footer_candidates",
        "header_block_ids",
        "footer_block_ids",
    ):
        for candidate in layout.get(key, []) or []:
            if isinstance(candidate, str):
                marginal_ids.add(candidate)

            elif isinstance(candidate, dict):
                block_id = candidate.get("block_id")

                if block_id:
                    marginal_ids.add(block_id)

    return marginal_ids


def is_table_content(block, tables):
    block_box = get_bounding_box(block)

    if block_box is None:
        return False

    for table in tables:
        table_box = get_bounding_box(table)

        containment = calculate_containment(
            block_box,
            table_box,
        )

        if containment >= TABLE_CONTAINMENT_THRESHOLD:
            return True

    return False


def is_short_heading_candidate(text):
    if not text:
        return False

    if len(text) > MAX_HEADING_CHARACTERS:
        return False

    if len(text.split()) > MAX_HEADING_WORDS:
        return False

    if "\n" in text:
        return False

    if text.endswith((".", ";", "?", "!")):
        return False

    return True


def detect_numbered_heading_level(text):
    match = NUMBERED_HEADING_PATTERN.match(text)

    if not match:
        return None

    numbering = match.group(1)

    if numbering.isalpha():
        return None

    level = numbering.count(".") + 1

    return min(level, MAX_HEADING_LEVEL)


def classify_block(
    block,
    page_number,
    body_font_size,
    tables,
    marginal_ids,
    has_active_section,
):
    text = get_block_text(block)
    metadata = block.get("metadata", {})

    font_size = get_block_font_size(block)
    bold_ratio = calculate_bold_ratio(block)

    font_ratio = (
        font_size / body_font_size
        if font_size and body_font_size
        else None
    )

    if not text:
        return "empty", None, "empty_text"

    if (
        block.get("block_id") in marginal_ids
        or metadata.get("content_type") == "marginal_text"
    ):
        return "marginal_text", None, "page_layout"

    if is_table_content(block, tables):
        return "table_text", None, "table_containment"

    if QUESTION_PATTERN.match(text):
        return "question", None, "faq_question"

    if ANSWER_PATTERN.match(text):
        return "answer", None, "faq_answer"

    short_candidate = is_short_heading_candidate(text)

    numbered_level = detect_numbered_heading_level(text)

    prominent_font = (
        font_ratio is not None
        and font_ratio >= 1.15
    )

    strongly_prominent_font = (
        font_ratio is not None
        and font_ratio >= 1.35
    )

    if short_candidate and APPENDIX_PATTERN.match(text):
        return "heading", 1, "appendix_heading"

    if short_candidate and numbered_level is not None:
        if prominent_font or bold_ratio >= 0.80:
            return (
                "heading",
                numbered_level,
                "numbered_heading",
            )

        if font_size is None and numbered_level > 1:
            return (
                "heading",
                numbered_level,
                "ocr_numbered_heading",
            )

    if (
        page_number == 1
        and not has_active_section
        and numbered_level is None
    ):
        if short_candidate and strongly_prominent_font:
            return (
                "document_title",
                None,
                "front_page_title",
            )

        if (
            len(text) <= 180
            and ":" in text
            and len(text.split()) <= 25
        ):
            return (
                "document_metadata",
                None,
                "front_page_metadata",
            )

    if LIST_PATTERN.match(text):
        return "list", None, "list_marker"

    if ":" in text:
        label, value = text.split(":", 1)

        if (
            0 < len(label.split()) <= 8
            and value.strip()
        ):
            return (
                "paragraph",
                None,
                "inline_label",
            )

    if short_candidate and strongly_prominent_font:
        level = (
            1
            if font_ratio >= 1.65
            else 2
        )

        return "heading", level, "font_hierarchy"

    return "paragraph", None, "default_body_text"


def create_section(
    sections,
    heading_stack,
    block,
    page_number,
    heading_level,
):
    while (
        heading_stack
        and heading_stack[-1]["level"] >= heading_level
    ):
        heading_stack.pop()

    section = {
        "section_id": f"section_{len(sections) + 1}",
        "text": get_block_text(block),
        "level": heading_level,
        "page_number": page_number,
        "block_id": block["block_id"],
        "parent_section_id": (
            heading_stack[-1]["section_id"]
            if heading_stack
            else None
        ),
    }

    sections.append(section)
    heading_stack.append(section)

    return section


def get_section_context(heading_stack):
    heading_path = [
        section["text"]
        for section in heading_stack
    ]

    return {
        "section_id": (
            heading_stack[-1]["section_id"]
            if heading_stack
            else None
        ),
        "root_section_id": (
            heading_stack[0]["section_id"]
            if heading_stack
            else None
        ),
        "parent_section_id": (
            heading_stack[-2]["section_id"]
            if len(heading_stack) > 1
            else None
        ),
        "heading_path": heading_path,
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
    }


def create_page_events(blocks, tables):
    events = [
        {
            "event_type": "text",
            "item": block,
        }
        for block in blocks
    ]

    sorted_tables = sorted(
        tables,
        key=lambda table: (
            get_bounding_box(table)
            or [0, 0, 0, 0]
        )[1],
    )

    for table in sorted_tables:
        table_box = get_bounding_box(table)

        event = {
            "event_type": "table",
            "item": table,
        }

        if table_box is None:
            events.append(event)
            continue

        insertion_index = len(events)

        for index, existing_event in enumerate(events):
            existing_box = get_bounding_box(
                existing_event["item"]
            )

            if (
                existing_box is not None
                and existing_box[1] > table_box[1]
            ):
                insertion_index = index
                break

        events.insert(insertion_index, event)

    return events


def reconstruct_document_structure(pages):
    logger.info(
        "document_structure_reconstruction_started",
        total_pages=len(pages),
    )

    body_font_size = estimate_body_font_size(pages)

    heading_stack = []
    sections = []
    document_titles = []
    classification_counts = Counter()

    ordered_pages = sorted(
        pages,
        key=lambda page: page["page_number"],
    )

    for page in ordered_pages:
        page_number = page["page_number"]

        blocks = get_page_blocks(page)

        tables = (
            page.get("content", {}).get("tables")
            or []
        )

        marginal_ids = get_marginal_block_ids(page)

        events = create_page_events(blocks, tables)

        for event in events:
            item = event["item"]

            if event["event_type"] == "table":
                context = get_section_context(
                    heading_stack
                )

                item.update(context)

                classification_counts["table"] += 1

                continue

            metadata = item.setdefault("metadata", {})

            (
                content_type,
                heading_level,
                classification_reason,
            ) = classify_block(
                block=item,
                page_number=page_number,
                body_font_size=body_font_size,
                tables=tables,
                marginal_ids=marginal_ids,
                has_active_section=bool(heading_stack),
            )

            if (
                content_type == "heading"
                and heading_level is not None
                and not metadata.get(
                    "excluded_from_indexing"
                )
            ):
                create_section(
                    sections=sections,
                    heading_stack=heading_stack,
                    block=item,
                    page_number=page_number,
                    heading_level=heading_level,
                )

            if content_type == "document_title":
                document_titles.append({
                    "text": get_block_text(item),
                    "page_number": page_number,
                    "block_id": item["block_id"],
                })

            context = get_section_context(
                heading_stack
            )

            metadata.update(context)

            metadata.update({
                "content_type": content_type,
                "heading_level": heading_level,
                "structure_inferred": True,
                "structure_classification_reason": (
                    classification_reason
                ),
                "structure_version": "2.0",
            })

            classification_counts[content_type] += 1

        logger.debug(
            "page_structure_reconstruction_completed",
            page_number=page_number,
            total_blocks=len(blocks),
            total_tables=len(tables),
            detected_sections=len(sections),
        )

    result = {
        "section_count": len(sections),
        "sections": sections,
        "document_titles": document_titles,
        "body_font_size": body_font_size,
        "content_type_distribution": dict(
            classification_counts
        ),
        "reconstruction_method": (
            "contextual_heuristic_v2"
        ),
    }

    logger.info(
        "document_structure_reconstruction_completed",
        total_sections=len(sections),
        total_document_titles=len(document_titles),
        body_font_size=body_font_size,
        content_type_distribution=dict(
            classification_counts
        ),
    )

    return result
