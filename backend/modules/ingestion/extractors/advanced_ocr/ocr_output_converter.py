from statistics import mean

import pymupdf
import structlog

from core.config import get_settings


logger = structlog.get_logger(__name__)
settings = get_settings()


def convert_pixel_bbox_to_pdf(
    bounding_box: list[float],
    render_metadata: dict
) -> list[float]:

    image_width = render_metadata["image_width"]
    image_height = render_metadata["image_height"]

    scale_x = render_metadata["page_width"] / image_width
    scale_y = render_metadata["page_height"] / image_height

    x_min, y_min, x_max, y_max = bounding_box

    # Keep coordinates within image boundaries.
    x_min = max(0, min(x_min, image_width))
    x_max = max(0, min(x_max, image_width))

    y_min = max(0, min(y_min, image_height))
    y_max = max(0, min(y_max, image_height))

    rectangle = pymupdf.Rect(
        min(x_min, x_max) * scale_x,
        min(y_min, y_max) * scale_y,
        max(x_min, x_max) * scale_x,
        max(y_min, y_max) * scale_y
    )

    derotation_matrix = pymupdf.Matrix(
        *render_metadata["derotation_matrix"]
    )

    rectangle = rectangle * derotation_matrix

    return [
        round(value, 3)
        for value in rectangle
    ]


def convert_paddle_ocr_result(
    paddle_result: dict,
    page_number: int,
    render_metadata: dict,
    applied_treatments: list[str] | None = None
) -> dict:

    logger.info(
        "paddle_ocr_conversion_started",
        page_number=page_number
    )

    content_blocks = []
    confidence_scores = []

    for region in paddle_result.get("lines", []):

        text = region["text"].strip()

        if not text:
            continue

        confidence = float(region["confidence"])

        bounding_box = convert_pixel_bbox_to_pdf(
            region["bounding_box_pixels"],
            render_metadata
        )

        line_number = len(content_blocks) + 1

        confidence_scores.append(confidence)

        span = {
            "text": text,
            "confidence": confidence,
            "bounding_box": bounding_box,
            "font_name": None,
            "font_size": None,
            "is_bold": None,
            "is_italic": None,
            "color": None,
            "granularity": "text_region"
        }

        line = {
            "line_number": line_number,
            "text": text,
            "bounding_box": bounding_box,
            "ocr_confidence": confidence,
            "spans": [span]
        }

        block = {
            "block_id": (
                f"p{page_number}_paddle_b{line_number}"
            ),
            "text": text,
            "metadata": {
                "page_number": page_number,
                "line_start": line_number,
                "line_end": line_number,
                "bounding_box": bounding_box,
                "content_type": "unclassified_text",
                "heading": None,
                "subheading": None,
                "heading_path": [],
                "language": None,
                "extraction_method": "ocr",
                "ocr_engine": "paddleocr",
                "ocr_confidence": confidence,
                "character_count": len(text),
                "word_count": len(text.split()),
                "source_polygon_pixels": region.get(
                    "polygon"
                )
            },
            "lines": [line]
        }

        content_blocks.append(block)

    full_text = "\n\n".join(
        block["text"]
        for block in content_blocks
    )

    average_confidence = (
        round(mean(confidence_scores), 2)
        if confidence_scores
        else None
    )

    low_confidence_regions = sum(
        confidence < settings.ocr_confidence_threshold
        for confidence in confidence_scores
    )

    warnings = []

    if not full_text.strip():
        warnings.append(
            "PaddleOCR returned no recognizable text"
        )

    if (
        average_confidence is not None
        and average_confidence
        < settings.ocr_confidence_threshold
    ):
        warnings.append(
            "PaddleOCR confidence remains below threshold"
        )

    result = {
        "page_number": page_number,
        "extraction_method": "ocr",
        "text": full_text,
        "content_blocks": content_blocks,
        "heading_candidates": [],
        "ocr_metadata": {
            "engine": "paddleocr",
            "model": paddle_result.get("model"),
            "processing_mode": "advanced",
            "detected_script": None,
            "script_confidence": None,
            "ocr_languages": paddle_result.get("language"),
            "language_detection_method": "configured_model",
            "average_confidence": average_confidence,
            "confidence_granularity": "text_region",
            "suggested_rotation": None,
            "applied_treatments": applied_treatments or [],
            "processing_time_ms": paddle_result.get(
                "processing_time_ms"
            ),
            "render_metadata": render_metadata
        },
        "statistics": {
            "block_count": len(content_blocks),
            "line_count": len(content_blocks),
            "character_count": len(full_text),
            "word_count": len(full_text.split()),
            "low_confidence_region_count": (
                low_confidence_regions
            )
        },
        "warnings": warnings,
        "status": (
            "extracted"
            if full_text.strip()
            else "no_text_detected"
        )
    }

    logger.info(
        "paddle_ocr_conversion_finished",
        page_number=page_number,
        block_count=len(content_blocks),
        average_confidence=average_confidence,
        low_confidence_regions=low_confidence_regions,
        status=result["status"]
    )

    return result