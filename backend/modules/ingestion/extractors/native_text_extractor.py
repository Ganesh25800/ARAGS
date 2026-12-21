import structlog


logger = structlog.get_logger(__name__)


def extract_native_text(page_analysis: dict) -> dict:

    page_number = page_analysis["page_number"]

    logger.info(
        "native_text_extraction_started",
        page_number=page_number
    )

    text_analysis = page_analysis["text_analysis"]

    source_blocks = text_analysis["blocks"]

    content_blocks = []

    line_number = 0

    for block_index, block in enumerate(
        source_blocks,
        start=1
    ):

        block_lines = []

        line_start = line_number + 1

        for line in block["lines"]:

            spans = line["spans"]

            line_text = " ".join(
                span["text"]
                for span in spans
                if span["text"]
            )

            if not line_text.strip():
                continue

            line_number += 1

            block_lines.append({
                "line_number": line_number,
                "text": line_text,
                "bounding_box": line["bounding_box"],
                "spans": spans
            })

        if not block_lines:
            continue

        block_text = "\n".join(
            line["text"]
            for line in block_lines
        )

        content_blocks.append({
            "block_id": f"p{page_number}_b{block_index}",
            "text": block_text,
            "metadata": {
                "page_number": page_number,
                "line_start": line_start,
                "line_end": line_number,
                "bounding_box": block["bounding_box"],
                "content_type": "unclassified_text",
                "heading": None,
                "subheading": None,
                "heading_path": [],
                "language": None,
                "extraction_method": "native",
                "character_count": len(block_text),
                "word_count": len(block_text.split())
            },
            "lines": block_lines
        })

    full_text = "\n\n".join(
        block["text"]
        for block in content_blocks
    )

    result = {
        "page_number": page_number,
        "extraction_method": "native",
        "text": full_text,
        "content_blocks": content_blocks,
        "heading_candidates": page_analysis.get(
            "structure_analysis", {}
        ).get("heading_candidates", []),
        "statistics": {
            "block_count": len(content_blocks),
            "line_count": line_number,
            "character_count": len(full_text),
            "word_count": len(full_text.split())
        }
    }

    logger.info(
        "native_text_extraction_completed",
        page_number=page_number,
        block_count=len(content_blocks),
        line_count=line_number,
        character_count=len(full_text)
    )

    return result