from statistics import mean
from time import perf_counter
import unicodedata

import pymupdf
import structlog

from PIL import Image
import pytesseract
from pytesseract import Output

from core.config import get_settings

from modules.ingestion.extractors.ocr_extractor import (
    preprocess_image,
    detect_ocr_language,
    build_ocr_content_blocks,
    merge_bounding_boxes,
)

from modules.ingestion.extractors.advanced_ocr.paddle_ocr_engine import (
    perform_paddle_ocr,
)


logger = structlog.get_logger(__name__)

settings = get_settings()

MAX_REGION_PIXELS = 25_000_000

MAX_IMAGE_REGIONS = 100

DUPLICATE_OVERLAP_THRESHOLD = 0.70


# ==================================================
# 1. NORMALIZE TEXT FOR DUPLICATE DETECTION
# ==================================================

def normalize_comparison_text(text: str) -> str:

    text = unicodedata.normalize(
        "NFKC",
        text
    ).casefold()

    return "".join(
        character
        for character in text
        if character.isalnum()
    )


# ==================================================
# 2. IDENTIFY IMAGE REGIONS
# ==================================================

def identify_image_regions(pdf_page) -> list[dict]:

    page_rectangle = (
        pdf_page.rect * pdf_page.derotation_matrix
    )

    regions = []

    seen_regions = set()

    for image in pdf_page.get_image_info():

        bounding_box = (
            pymupdf.Rect(image["bbox"])
            & page_rectangle
        )

        if bounding_box.is_empty:

            continue

        region_key = tuple(
            round(value, 3)
            for value in bounding_box
        )

        if region_key in seen_regions:

            continue

        seen_regions.add(region_key)

        regions.append({
            "region_id": len(regions) + 1,
            "bounding_box": list(bounding_box),
            "width_pixels": image.get("width"),
            "height_pixels": image.get("height")
        })

    if len(regions) > MAX_IMAGE_REGIONS:

        raise ValueError(
            "Page exceeds maximum selective OCR regions"
        )

    return regions


# ==================================================
# 3. RENDER INDIVIDUAL IMAGE REGION
# ==================================================

def render_image_region(
    pdf_page,
    region: dict
) -> tuple[Image.Image, dict]:

    dpi = settings.ocr_dpi

    scale = dpi / 72

    unrotated_rectangle = pymupdf.Rect(
        region["bounding_box"]
    )

    rotated_rectangle = (
        unrotated_rectangle
        * pdf_page.rotation_matrix
    ) & pdf_page.rect

    if rotated_rectangle.is_empty:

        raise ValueError("Empty image region")

    estimated_pixels = (
        rotated_rectangle.width
        * rotated_rectangle.height
        * scale
        * scale
    )

    if estimated_pixels > MAX_REGION_PIXELS:

        raise ValueError(
            "Image region exceeds OCR pixel limit"
        )

    pixmap = pdf_page.get_pixmap(
        dpi=dpi,
        clip=rotated_rectangle,
        colorspace=pymupdf.csRGB,
        alpha=False
    )

    if pixmap.width == 0 or pixmap.height == 0:

        raise ValueError("Unable to render image region")

    image = Image.frombytes(
        "RGB",
        (pixmap.width, pixmap.height),
        pixmap.samples
    )

    # Map cropped image coordinates back into
    # the original PDF page coordinate system.

    translation_matrix = pymupdf.Matrix(
        1,
        0,
        0,
        1,
        pixmap.x / scale,
        pixmap.y / scale
    )

    coordinate_matrix = (
        translation_matrix
        * pdf_page.derotation_matrix
    )

    render_metadata = {
        "dpi": dpi,
        "image_width": image.width,
        "image_height": image.height,
        "page_width": image.width / scale,
        "page_height": image.height / scale,
        "page_rotation": pdf_page.rotation,
        "derotation_matrix": list(
            coordinate_matrix
        ),
        "region_bounding_box": (
            region["bounding_box"]
        ),
        "coordinate_system": "unrotated_top_left"
    }

    return image, render_metadata


# ==================================================
# 4. CALCULATE OCR CONFIDENCE
# ==================================================

def calculate_average_confidence(
    content_blocks: list[dict]
) -> float | None:

    confidences = [
        float(span["confidence"])
        for block in content_blocks
        for line in block["lines"]
        for span in line["spans"]
        if span.get("confidence") is not None
    ]

    if not confidences:

        return None

    return round(
        mean(confidences),
        2
    )


# ==================================================
# 5. PRIMARY SELECTIVE OCR — TESSERACT
# ==================================================

def run_tesseract_region(
    image: Image.Image,
    page_number: int,
    render_metadata: dict
) -> dict:

    processed_image = preprocess_image(
        image
    )

    language_result = detect_ocr_language(
        processed_image
    )

    languages = language_result[
        "ocr_languages"
    ]

    # PSM 11 is suitable for sparse text
    # inside images, labels and diagrams.

    ocr_data = pytesseract.image_to_data(
        processed_image,
        lang=languages,
        config="--oem 1 --psm 11",
        output_type=Output.DICT,
        timeout=settings.ocr_timeout_seconds
    )

    blocks = build_ocr_content_blocks(
        ocr_data,
        page_number,
        render_metadata
    )

    return {
        "engine": "tesseract",
        "content_blocks": blocks,
        "average_confidence": (
            calculate_average_confidence(blocks)
        ),
        "ocr_languages": languages,
        "warnings": language_result["warnings"]
    }


# ==================================================
# 6. CONVERT PADDLEOCR OUTPUT
# ==================================================

def convert_paddle_region_data(
    paddle_result: dict
) -> dict:

    # Convert PaddleOCR line results into the
    # format accepted by our existing block builder.

    ocr_data = {
        "text": [],
        "conf": [],
        "block_num": [],
        "par_num": [],
        "line_num": [],
        "left": [],
        "top": [],
        "width": [],
        "height": []
    }

    for index, line in enumerate(
        paddle_result.get("lines", []),
        start=1
    ):

        text = line["text"].strip()

        if not text:

            continue

        x0, y0, x1, y1 = line[
            "bounding_box_pixels"
        ]

        ocr_data["text"].append(text)

        ocr_data["conf"].append(
            line["confidence"]
        )

        ocr_data["block_num"].append(index)

        ocr_data["par_num"].append(1)

        ocr_data["line_num"].append(1)

        ocr_data["left"].append(x0)

        ocr_data["top"].append(y0)

        ocr_data["width"].append(x1 - x0)

        ocr_data["height"].append(y1 - y0)

    return ocr_data


# ==================================================
# 7. SECONDARY SELECTIVE OCR — PADDLEOCR
# ==================================================

def run_paddle_region(
    image: Image.Image,
    page_number: int,
    render_metadata: dict
) -> dict:

    paddle_result = perform_paddle_ocr(
        image
    )

    ocr_data = convert_paddle_region_data(
        paddle_result
    )

    blocks = build_ocr_content_blocks(
        ocr_data,
        page_number,
        render_metadata
    )

    return {
        "engine": "paddleocr",
        "content_blocks": blocks,
        "average_confidence": (
            calculate_average_confidence(blocks)
        ),
        "ocr_languages": paddle_result.get(
            "language"
        ),
        "warnings": []
    }


# ==================================================
# 8. SELECT BETTER OCR RESULT
# ==================================================

def count_result_characters(
    result: dict
) -> int:

    return sum(
        len(block["text"])
        for block in result["content_blocks"]
    )


def select_region_result(
    primary_result: dict,
    secondary_result: dict
) -> dict:

    primary_characters = (
        count_result_characters(primary_result)
    )

    secondary_characters = (
        count_result_characters(secondary_result)
    )

    primary_confidence = (
        primary_result["average_confidence"] or 0
    )

    secondary_confidence = (
        secondary_result["average_confidence"] or 0
    )

    if secondary_characters == 0:

        return primary_result

    if primary_characters == 0:

        return secondary_result

    # Prevent selection of a higher-confidence
    # result that loses too much extracted text.

    coverage_ratio = (
        secondary_characters / primary_characters
    )

    if coverage_ratio < 0.85:

        return primary_result

    if secondary_confidence > primary_confidence:

        return secondary_result

    return primary_result


# ==================================================
# 9. CALCULATE SPATIAL OVERLAP
# ==================================================

def calculate_overlap(
    first_box: list,
    second_box: list
) -> float:

    first_rectangle = pymupdf.Rect(first_box)

    second_rectangle = pymupdf.Rect(second_box)

    intersection = (
        first_rectangle & second_rectangle
    )

    if intersection.is_empty:

        return 0.0

    smaller_area = min(
        first_rectangle.get_area(),
        second_rectangle.get_area()
    )

    if smaller_area <= 0:

        return 0.0

    return (
        intersection.get_area() / smaller_area
    )


# ==================================================
# 10. IDENTIFY EXISTING NATIVE TEXT
# ==================================================

def get_native_text_lines(
    page_result: dict
) -> list[dict]:

    native_result = (
        page_result["content"].get("native_text")
        or {}
    )

    return [
        line
        for block in native_result.get(
            "content_blocks", []
        )
        for line in block.get("lines", [])
    ]


# ==================================================
# 11. DETECT DUPLICATE OCR LINES
# ==================================================

def is_duplicate_line(
    candidate_line: dict,
    existing_lines: list[dict]
) -> bool:

    candidate_text = normalize_comparison_text(
        candidate_line["text"]
    )

    candidate_box = candidate_line.get(
        "bounding_box"
    )

    if not candidate_text or not candidate_box:

        return False

    for existing_line in existing_lines:

        existing_box = existing_line.get(
            "bounding_box"
        )

        if not existing_box:

            continue

        overlap = calculate_overlap(
            candidate_box,
            existing_box
        )

        if overlap < DUPLICATE_OVERLAP_THRESHOLD:

            continue

        existing_text = normalize_comparison_text(
            existing_line.get("text", "")
        )

        if candidate_text == existing_text:

            return True

    return False


# ==================================================
# 12. REMOVE DUPLICATES AND REBUILD BLOCKS
# ==================================================

def merge_region_blocks(
    page_number: int,
    region_id: int,
    content_blocks: list[dict],
    existing_lines: list[dict],
    line_counter: int,
    engine: str
) -> tuple[list[dict], int, int]:

    final_blocks = []

    removed_duplicates = 0

    for block in content_blocks:

        retained_lines = []

        for line in block["lines"]:

            if is_duplicate_line(
                line,
                existing_lines
            ):

                removed_duplicates += 1

                continue

            line_counter += 1

            line["line_number"] = line_counter

            retained_lines.append(line)

            existing_lines.append(line)

        if not retained_lines:

            continue

        block_text = "\n".join(
            line["text"]
            for line in retained_lines
        )

        block["block_id"] = (
            f"p{page_number}_region{region_id}"
            f"_ocr_b{len(final_blocks) + 1}"
        )

        block["text"] = block_text

        block["lines"] = retained_lines

        metadata = block["metadata"]

        metadata.update({
            "line_start": (
                retained_lines[0]["line_number"]
            ),
            "line_end": (
                retained_lines[-1]["line_number"]
            ),
            "bounding_box": merge_bounding_boxes([
                line["bounding_box"]
                for line in retained_lines
            ]),
            "character_count": len(block_text),
            "word_count": len(block_text.split()),
            "extraction_method": "ocr",
            "ocr_processing_mode": "selective",
            "ocr_engine": engine,
            "image_region_id": region_id,
            "ocr_confidence": (
                calculate_average_confidence([block])
            )
        })

        final_blocks.append(block)

    return (
        final_blocks,
        line_counter,
        removed_duplicates
    )


# ==================================================
# 13. PROCESS SINGLE IMAGE REGION
# ==================================================

def process_image_region(
    pdf_page,
    region: dict,
    page_number: int
) -> dict:

    image, render_metadata = render_image_region(
        pdf_page,
        region
    )

    warnings = []

    try:

        primary_result = run_tesseract_region(
            image,
            page_number,
            render_metadata
        )

    except Exception as error:

        primary_result = None

        warnings.append(
            f"Tesseract region OCR failed: "
            f"{type(error).__name__}"
        )

    advanced_enabled = (
        settings.ocr_advanced_processing_enabled
        and settings.ocr_secondary_engine_enabled
    )

    selected_result = primary_result

    secondary_attempted = False

    primary_confidence = (
        primary_result["average_confidence"]
        if primary_result
        else None
    )

    requires_secondary = (
        primary_result is None
        or primary_confidence is None
        or primary_confidence
        < settings.ocr_confidence_threshold
    )

    if advanced_enabled and requires_secondary:

        secondary_attempted = True

        try:

            secondary_result = run_paddle_region(
                image,
                page_number,
                render_metadata
            )

            if primary_result is None:

                selected_result = secondary_result

            else:

                selected_result = select_region_result(
                    primary_result,
                    secondary_result
                )

        except Exception as error:

            warnings.append(
                f"PaddleOCR region processing failed: "
                f"{type(error).__name__}"
            )

    if selected_result is None:

        raise RuntimeError(
            "No OCR engine successfully processed "
            "the image region"
        )

    selected_result["warnings"].extend(
        warnings
    )

    selected_result["secondary_attempted"] = (
        secondary_attempted
    )

    selected_result["region_id"] = (
        region["region_id"]
    )

    selected_result["bounding_box"] = (
        region["bounding_box"]
    )

    selected_result["status"] = (
        "extracted"
        if selected_result["content_blocks"]
        else "no_text_detected"
    )

    return selected_result


# ==================================================
# 14. MAIN SELECTIVE OCR PIPELINE
# ==================================================

def extract_selective_ocr(
    pdf_page,
    page_result: dict
) -> dict:

    start_time = perf_counter()

    if not settings.ocr_enabled:

        raise RuntimeError("OCR is disabled")

    page_number = page_result["page_number"]

    logger.info(
        "selective_ocr_started",
        page_number=page_number
    )

    regions = identify_image_regions(
        pdf_page
    )

    existing_lines = get_native_text_lines(
        page_result
    )

    all_blocks = []

    region_results = []

    warnings = []

    total_duplicates = 0

    line_counter = 0

    for region in regions:

        result = process_image_region(
            pdf_page,
            region,
            page_number
        )

        (
            retained_blocks,
            line_counter,
            duplicate_count
        ) = merge_region_blocks(
            page_number=page_number,
            region_id=region["region_id"],
            content_blocks=result["content_blocks"],
            existing_lines=existing_lines,
            line_counter=line_counter,
            engine=result["engine"]
        )

        all_blocks.extend(
            retained_blocks
        )

        total_duplicates += duplicate_count

        warnings.extend(
            result["warnings"]
        )

        region_results.append({
            "region_id": region["region_id"],
            "bounding_box": region["bounding_box"],
            "engine": result["engine"],
            "status": result["status"],
            "average_confidence": (
                result["average_confidence"]
            ),
            "retained_blocks": len(
                retained_blocks
            ),
            "removed_duplicates": duplicate_count,
            "secondary_attempted": (
                result["secondary_attempted"]
            )
        })

    full_text = "\n\n".join(
        block["text"]
        for block in all_blocks
    )

    average_confidence = (
        calculate_average_confidence(
            all_blocks
        )
    )

    processing_time_ms = round(
        (perf_counter() - start_time) * 1000,
        2
    )

    needs_review = any(
        block["metadata"]["ocr_confidence"] is not None
        and block["metadata"]["ocr_confidence"]
        < settings.ocr_confidence_threshold
        for block in all_blocks
    )

    if needs_review:

        warnings.append(
            "Selective OCR confidence below threshold"
        )

    final_result = {
        "page_number": page_number,
        "extraction_method": "ocr",
        "text": full_text,
        "content_blocks": all_blocks,
        "heading_candidates": [],

        "ocr_metadata": {
            "engine": "selective_ocr",
            "processing_mode": "selective",
            "average_confidence": average_confidence,
            "processing_time_ms": processing_time_ms,
            "region_count": len(regions),
            "regions": region_results,
            "removed_duplicate_lines": total_duplicates,
            "quality_status": (
                "needs_review"
                if needs_review
                else "unverified"
            )
        },

        "statistics": {
            "block_count": len(all_blocks),
            "line_count": sum(
                len(block["lines"])
                for block in all_blocks
            ),
            "character_count": len(full_text),
            "word_count": len(full_text.split())
        },

        "warnings": warnings,

        "status": (
            "extracted"
            if full_text.strip()
            else "no_text_detected"
        )
    }

    logger.info(
        "selective_ocr_completed",
        page_number=page_number,
        region_count=len(regions),
        extracted_blocks=len(all_blocks),
        removed_duplicates=total_duplicates,
        average_confidence=average_confidence,
        processing_time_ms=processing_time_ms,
        status=final_result["status"]
    )

    return final_result