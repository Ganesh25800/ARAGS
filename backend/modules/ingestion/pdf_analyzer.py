
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import hashlib

import pymupdf
import structlog


logger = structlog.get_logger(__name__)


def analyze_pdf(pdf_path: str | Path) -> dict:
    """
    Analyze PDF structure and recommend processing
    strategies for every page.
    """

    pdf_path = Path(pdf_path)

    # Basic file validation

    if not pdf_path.is_file():
        raise FileNotFoundError("PDF file does not exist")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Unsupported file format")

    if pdf_path.stat().st_size == 0:
        raise ValueError("PDF file is empty")

    logger.info("pdf_analysis_started")

    # Generate file checksum

    with pdf_path.open("rb") as file:
        checksum = hashlib.file_digest(
            file, "sha256"
        ).hexdigest()

    with pymupdf.open(pdf_path) as document:

        if not document.is_pdf:
            raise ValueError("Invalid PDF document")

        if document.needs_pass:
            raise ValueError("Password-protected PDF")

        # Document-level metadata

        metadata = document.metadata or {}

        analysis = {
            "document_metadata": {
                "file_name": pdf_path.name,
                "file_type": "pdf",
                "file_size_bytes": pdf_path.stat().st_size,
                "checksum_sha256": checksum,
                "title": metadata.get("title") or None,
                "author": metadata.get("author") or None,
                "subject": metadata.get("subject") or None,
                "keywords": metadata.get("keywords") or None,
                "creator": metadata.get("creator") or None,
                "producer": metadata.get("producer") or None,
                "created_at": metadata.get("creationDate") or None,
                "modified_at": metadata.get("modDate") or None,
                "pdf_format": metadata.get("format"),
                "total_pages": document.page_count,
                "is_encrypted": document.is_encrypted,
                "is_repaired": document.is_repaired,
                "processed_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "table_of_contents": document.get_toc(),
            },
            "pages": [],
            "summary": {},
        }

        # Analyze every page

        for page in document:

            page_number = page.number + 1

            logger.info(
                "page_analysis_started",
                page_number=page_number,
            )

            warnings = []

            # Use unrotated coordinates for layout analysis

            page_rect = page.rect * page.derotation_matrix
            page_area = max(page_rect.get_area(), 1)

            # 1. Text analysis
            # Disable embedded image bytes in text output.

            page_data = page.get_text(
                "dict",
                flags=(
                    pymupdf.TEXTFLAGS_DICT
                    & ~pymupdf.TEXT_PRESERVE_IMAGES
                ),
                sort=True,
            )

            text_blocks = []
            font_sizes = Counter()
            font_names = Counter()

            total_characters = 0
            total_words = 0

            for block in page_data.get("blocks", []):

                if block.get("type") != 0:
                    continue

                block_lines = []

                for line in block.get("lines", []):

                    line_spans = []

                    for span in line.get("spans", []):

                        text = span.get("text", "").strip()

                        if not text:
                            continue

                        font_size = round(span["size"], 2)
                        font_name = span["font"]
                        flags = span.get("flags", 0)

                        total_characters += len(text)
                        total_words += len(text.split())

                        font_sizes[font_size] += len(text)
                        font_names[font_name] += len(text)

                        line_spans.append({
                            "text": text,
                            "font_name": font_name,
                            "font_size": font_size,
                            "is_bold": bool(flags & 16),
                            "is_italic": bool(flags & 2),
                            "color": span.get("color"),
                            "bounding_box": list(span["bbox"]),
                        })

                    if line_spans:
                        block_lines.append({
                            "bounding_box": list(line["bbox"]),
                            "direction": list(line["dir"]),
                            "spans": line_spans,
                        })

                if block_lines:
                    text_blocks.append({
                        "block_id": len(text_blocks) + 1,
                        "bounding_box": list(block["bbox"]),
                        "lines": block_lines,
                    })

            has_text = total_characters > 0

            # 2. Image analysis

            images = []
            largest_image_coverage = 0.0

            for image in page.get_image_info():

                image_bbox = pymupdf.Rect(image["bbox"])

                visible_bbox = image_bbox & page_rect

                coverage = min(
                    visible_bbox.get_area() / page_area,
                    1.0,
                )

                largest_image_coverage = max(
                    largest_image_coverage,
                    coverage,
                )

                images.append({
                    "image_id": len(images) + 1,
                    "width_pixels": image.get("width"),
                    "height_pixels": image.get("height"),
                    "bounding_box": list(image_bbox),
                    "page_coverage_percent": round(
                        coverage * 100, 2
                    ),
                })

            has_images = bool(images)

            # 3. Vector graphics analysis

            drawings = page.get_drawings()

            graphics = [
                {
                    "graphic_id": index + 1,
                    "bounding_box": list(drawing["rect"]),
                    "drawing_type": drawing.get("type"),
                }
                for index, drawing in enumerate(drawings)
            ]

            has_graphics = bool(graphics)

            # 4. Table analysis

            tables = []
            table_detection_completed = False

            try:
                table_finder = page.find_tables()

                for table in table_finder.tables:

                    tables.append({
                        "table_id": len(tables) + 1,
                        "row_count": table.row_count,
                        "column_count": table.col_count,
                        "bounding_box": list(table.bbox),
                        "cells": [
                            list(cell) if cell else None
                            for cell in table.cells
                        ],
                    })

                table_detection_completed = True

            except Exception as error:

                warnings.append("Table detection failed")

                logger.warning(
                    "table_detection_failed",
                    page_number=page_number,
                    error_type=type(error).__name__,
                )

            has_tables = (
                bool(tables)
                if table_detection_completed
                else None
            )

            # 5. Typography and heading candidates

            dominant_font_size = (
                font_sizes.most_common(1)[0][0]
                if font_sizes
                else None
            )

            heading_candidates = []

            if dominant_font_size is not None:

                for block in text_blocks:

                    for line in block["lines"]:

                        spans = line["spans"]

                        line_text = " ".join(
                            span["text"] for span in spans
                        )

                        max_font_size = max(
                            span["font_size"]
                            for span in spans
                        )

                        is_bold = any(
                            span["is_bold"]
                            for span in spans
                        )

                        is_larger = (
                            max_font_size
                            >= dominant_font_size * 1.2
                        )

                        if (
                            (is_larger or is_bold)
                            and len(line_text) <= 200
                        ):
                            heading_candidates.append({
                                "text": line_text,
                                "font_size": max_font_size,
                                "is_bold": is_bold,
                                "bounding_box": line["bounding_box"],
                                "is_inferred": True,
                            })

            # 6. Page classification

            if not has_text and not has_images and not has_graphics:

                page_type = "blank"

            elif not has_text and largest_image_coverage >= 0.60:

                page_type = "likely_scanned"

            elif has_text and has_images:

                page_type = "mixed"

            elif has_text:

                page_type = "native"

            else:

                page_type = "graphical"

            # 7. Determine processing treatments

            treatments = []

            if page_type == "blank":

                treatments.append("skip_page")

            else:

                if has_text:
                    treatments.append("native_text_extraction")

                if page_type == "likely_scanned":
                    treatments.append("full_page_ocr")

                elif has_images:
                    treatments.append("image_region_analysis")

                    if has_text:
                        treatments.append("selective_ocr_if_needed")
                    else:
                        treatments.append("ocr_if_text_detected")

                if has_tables:
                    treatments.append("table_extraction")

                if has_graphics:
                    treatments.append("vector_graphics_analysis")

                if page_type == "graphical":
                    treatments.append("visual_content_analysis")

                if not has_text or largest_image_coverage >= 0.60:
                    treatments.append("visual_layout_analysis")

                treatments.append("structure_reconstruction")

                treatments.append("language_detection")

            # 8. Build page analysis result

            page_analysis = {
                "page_number": page_number,
                "page_type": page_type,

                "dimensions": {
                    "width_points": page.rect.width,
                    "height_points": page.rect.height,
                    "rotation": page.rotation,
                    "orientation": (
                        "landscape"
                        if page.rect.width > page.rect.height
                        else "portrait"
                    ),
                    "coordinate_system": "unrotated_top_left",
                },

                "features": {
                    "has_text": has_text,
                    "has_images": has_images,
                    "has_tables": has_tables,
                    "has_vector_graphics": has_graphics,
                },

                "text_analysis": {
                    "character_count": total_characters,
                    "estimated_word_count": total_words,
                    "block_count": len(text_blocks),
                    "dominant_font_size": dominant_font_size,
                    "font_sizes": dict(font_sizes),
                    "font_names": dict(font_names),
                    "blocks": text_blocks,
                },

                "image_analysis": {
                    "image_count": len(images),
                    "largest_image_coverage_percent": round(
                        largest_image_coverage * 100, 2
                    ),
                    "images": images,
                },

                "table_analysis": {
                    "detection_completed": table_detection_completed,
                    "table_count": len(tables),
                    "tables": tables,
                },

                "graphics_analysis": {
                    "drawing_count": len(graphics),
                    "drawings": graphics,
                },

                "structure_analysis": {
                    "heading_candidates": heading_candidates,
                },

                "recommended_treatments": treatments,
                "warnings": warnings,
            }

            analysis["pages"].append(page_analysis)

            logger.info(
                "page_analysis_completed",
                page_number=page_number,
                page_type=page_type,
                image_count=len(images),
                table_count=len(tables),
            )

        # 9. Generate document summary

        page_types = Counter(
            page["page_type"]
            for page in analysis["pages"]
        )

        analysis["summary"] = {
            "page_type_distribution": dict(page_types),

            "pages_with_text": [
                page["page_number"]
                for page in analysis["pages"]
                if page["features"]["has_text"]
            ],

            "pages_with_images": [
                page["page_number"]
                for page in analysis["pages"]
                if page["features"]["has_images"]
            ],

            "pages_with_tables": [
                page["page_number"]
                for page in analysis["pages"]
                if page["features"]["has_tables"]
            ],

            "pages_with_graphics": [
                page["page_number"]
                for page in analysis["pages"]
                if page["features"]["has_vector_graphics"]
            ],

            "pages_requiring_ocr": [
                page["page_number"]
                for page in analysis["pages"]
                if "full_page_ocr"
                in page["recommended_treatments"]
            ],

            "pages_requiring_selective_ocr_review": [
                page["page_number"]
                for page in analysis["pages"]
                if "selective_ocr_if_needed"
                in page["recommended_treatments"]
                or "ocr_if_text_detected"
                in page["recommended_treatments"]
            ],

            "blank_pages": [
                page["page_number"]
                for page in analysis["pages"]
                if page["page_type"] == "blank"
            ],
        }

    logger.info(
        "pdf_analysis_completed",
        total_pages=analysis["document_metadata"]["total_pages"],
    )

    return analysis
