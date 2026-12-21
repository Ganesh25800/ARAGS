import math
import re
import unicodedata

from modules.ingestion.processors.visual_layout_processor import (
    get_page_blocks,
)


def normalize_text(text: str) -> str:

    text = unicodedata.normalize("NFC", text)

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = text.replace("\u00a0", " ")

    text = "".join(
        character
        for character in text
        if (
            unicodedata.category(character) != "Cc"
            or character in "\n\t"
        )
    )

    text = re.sub(r"[ \t]+", " ", text)

    text = "\n".join(
        line.strip()
        for line in text.splitlines()
    )

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def normalize_bounding_box(
    bbox,
    page_width: float,
    page_height: float
):

    if bbox is None:
        return None

    if len(bbox) != 4:
        return None

    try:

        values = [float(value) for value in bbox]

    except (ValueError, TypeError):

        return None

    if not all(math.isfinite(value) for value in values):
        return None

    x1, y1, x2, y2 = values

    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))

    return [
        round(max(0, min(x1, page_width)), 3),
        round(max(0, min(y1, page_height)), 3),
        round(max(0, min(x2, page_width)), 3),
        round(max(0, min(y2, page_height)), 3)
    ]


def normalize_document(pages: list[dict]) -> dict:

    statistics = {
        "normalized_blocks": 0,
        "normalized_lines": 0,
        "normalized_spans": 0,
        "corrected_bounding_boxes": 0,
        "invalid_bounding_boxes": 0,
        "normalized_table_cells": 0
    }

    for page in pages:

        dimensions = page["dimensions"]

        width = dimensions["width_points"]
        height = dimensions["height_points"]

        if dimensions.get("rotation") in (90, 270):
            width, height = height, width

        def normalize_coordinates(item):

            original_bbox = item.get("bounding_box")

            if original_bbox is None:
                return

            item.setdefault(
                "original_bounding_box",
                original_bbox
            )

            normalized_bbox = normalize_bounding_box(
                original_bbox,
                width,
                height
            )

            item["normalized_bounding_box"] = (
                normalized_bbox
            )

            if normalized_bbox is None:

                statistics[
                    "invalid_bounding_boxes"
                ] += 1

            elif any(
                abs(float(a) - b) > 0.001
                for a, b in zip(
                    original_bbox,
                    normalized_bbox
                )
            ):

                statistics[
                    "corrected_bounding_boxes"
                ] += 1

        for block in get_page_blocks(page):

            metadata = block["metadata"]

            normalized_text = normalize_text(
                block["text"]
            )

            block["normalized_text"] = normalized_text

            metadata["normalized_character_count"] = len(
                normalized_text
            )

            metadata["normalized_word_count"] = len(
                normalized_text.split()
            )

            normalize_coordinates(metadata)

            statistics["normalized_blocks"] += 1

            for line in block.get("lines", []):

                line["normalized_text"] = normalize_text(
                    line["text"]
                )

                normalize_coordinates(line)

                statistics["normalized_lines"] += 1

                for span in line.get("spans", []):

                    span["normalized_text"] = (
                        normalize_text(span["text"])
                    )

                    normalize_coordinates(span)

                    statistics["normalized_spans"] += 1

        for table in page["content"].get("tables") or []:

            normalize_coordinates(table)

            table["normalized_rows"] = [
                [
                    normalize_text(cell)
                    if cell is not None else None
                    for cell in row
                ]
                for row in table.get("rows", [])
            ]

            for cell in table.get("cells", []):

                cell["normalized_text"] = (
                    normalize_text(cell["text"])
                    if cell.get("text") is not None
                    else None
                )

                normalize_coordinates(cell)

                statistics[
                    "normalized_table_cells"
                ] += 1

        for content_type in ("images", "graphics"):

            for item in page["content"].get(
                content_type
            ) or []:

                normalize_coordinates(item)

    return statistics