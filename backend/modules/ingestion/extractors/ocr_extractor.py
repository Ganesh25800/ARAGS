from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean
from time import perf_counter

import pymupdf
import pytesseract
import structlog

from PIL import Image, ImageOps
from pytesseract import Output

from core.config import get_settings


logger = structlog.get_logger(__name__)

settings = get_settings()


SCRIPT_LANGUAGE_MAP = {
    "Latin": ["eng"],
    "Devanagari": ["hin", "mar", "san"],
    "Telugu": ["tel"],
    "Tamil": ["tam"],
    "Kannada": ["kan"],
    "Malayalam": ["mal"],
    "Bengali": ["ben"],
    "Gujarati": ["guj"],
    "Gurmukhi": ["pan"],
    "Arabic": ["ara", "urd", "fas"],
    "Cyrillic": ["rus", "ukr"],
    "Han": ["chi_sim", "chi_tra"],
    "Japanese": ["jpn"],
    "Korean": ["kor"],
    "Hangul": ["kor"],
    "Thai": ["tha"],
    "Greek": ["ell"],
    "Hebrew": ["heb"],
    "Vietnamese": ["vie"]
}


@lru_cache(maxsize=1)
def get_available_languages() -> frozenset[str]:

    return frozenset(
        pytesseract.get_languages(config="")
    )


# --------------------------------------------------
# 1. Render PDF page
# --------------------------------------------------

def render_pdf_page(
    pdf_path: str | Path,
    page_number: int
) -> tuple[Image.Image, dict]:

    with pymupdf.open(pdf_path) as document:

        page = document.load_page(page_number - 1)

        dpi = settings.ocr_dpi

        scale = dpi / 72

        # Prevent excessive image memory consumption.
        estimated_pixels = (
            page.rect.width * scale
            * page.rect.height * scale
        )

        if estimated_pixels > 25_000_000:

            raise ValueError(
                "OCR page exceeds maximum pixel limit"
            )

        pixmap = page.get_pixmap(
            dpi=dpi,
            colorspace=pymupdf.csRGB,
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            (pixmap.width, pixmap.height),
            pixmap.samples
        )

        render_metadata = {
            "dpi": dpi,
            "image_width": image.width,
            "image_height": image.height,
            "page_width": page.rect.width,
            "page_height": page.rect.height,
            "page_rotation": page.rotation,
            "derotation_matrix": list(
                page.derotation_matrix
            )
        }

    return image, render_metadata


# --------------------------------------------------
# 2. Image preprocessing
# --------------------------------------------------

def preprocess_image(
    image: Image.Image
) -> Image.Image:

    grayscale_image = ImageOps.grayscale(image)

    enhanced_image = ImageOps.autocontrast(
        grayscale_image
    )

    return enhanced_image


# --------------------------------------------------
# 3. Script and OCR language detection
# --------------------------------------------------

def detect_ocr_language(
    image: Image.Image
) -> dict:

    available_languages = get_available_languages()

    default_language = settings.ocr_default_language

    if default_language not in available_languages:

        raise RuntimeError(
            "Configured default OCR language "
            "is not installed"
        )

    result = {
        "detected_script": None,
        "script_confidence": None,
        "ocr_languages": default_language,
        "language_detection_method": "default",
        "orientation_degrees": None,
        "suggested_rotation": None,
        "warnings": []
    }

    if "osd" not in available_languages:

        result["warnings"].append(
            "Tesseract OSD model is unavailable"
        )

        return result

    try:

        osd_result = pytesseract.image_to_osd(
            image,
            output_type=Output.DICT,
            timeout=settings.ocr_timeout_seconds
        )

        script = osd_result.get("script")

        script_confidence = float(
            osd_result.get("script_conf", 0)
        )

        result["detected_script"] = script

        result["script_confidence"] = (
            script_confidence
        )

        result["orientation_degrees"] = (
            osd_result.get("orientation")
        )

        result["suggested_rotation"] = (
            osd_result.get("rotate")
        )

        candidate_languages = (
            SCRIPT_LANGUAGE_MAP.get(script, [])
        )

        installed_candidates = [
            language
            for language in candidate_languages
            if language in available_languages
        ]

        if script_confidence >= 5 and installed_candidates:

            selected_languages = list(
                dict.fromkeys(
                    installed_candidates
                    + [default_language]
                )
            )

            result["ocr_languages"] = "+".join(
                selected_languages
            )

            result["language_detection_method"] = (
                "script_based"
            )

        else:

            result["warnings"].append(
                "Script detection uncertain; "
                "using default OCR language"
            )

    except (
        pytesseract.TesseractError,
        RuntimeError
    ):

        result["warnings"].append(
            "Script detection failed; "
            "using default OCR language"
        )

    return result


# --------------------------------------------------
# 4. Perform OCR
# --------------------------------------------------

def perform_ocr(
    image: Image.Image,
    languages: str
) -> dict:

    return pytesseract.image_to_data(
        image,
        lang=languages,
        config="--oem 1 --psm 3",
        output_type=Output.DICT,
        timeout=settings.ocr_timeout_seconds
    )


# --------------------------------------------------
# 5. Coordinate conversion
# --------------------------------------------------

def convert_bounding_box(
    left: int,
    top: int,
    width: int,
    height: int,
    render_metadata: dict
) -> list[float]:

    scale_x = (
        render_metadata["page_width"]
        / render_metadata["image_width"]
    )

    scale_y = (
        render_metadata["page_height"]
        / render_metadata["image_height"]
    )

    rectangle = pymupdf.Rect(
        left * scale_x,
        top * scale_y,
        (left + width) * scale_x,
        (top + height) * scale_y
    )

    derotation_matrix = pymupdf.Matrix(
        *render_metadata["derotation_matrix"]
    )

    rectangle = rectangle * derotation_matrix

    return [
        round(value, 3)
        for value in rectangle
    ]


def merge_bounding_boxes(
    boxes: list[list[float]]
) -> list[float]:

    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes)
    ]


# --------------------------------------------------
# 6. Construct structured content blocks
# --------------------------------------------------

def build_ocr_content_blocks(
    ocr_data: dict,
    page_number: int,
    render_metadata: dict
) -> list[dict]:

    grouped_blocks = defaultdict(
        lambda: defaultdict(list)
    )

    for index, raw_text in enumerate(
        ocr_data["text"]
    ):

        text = raw_text.strip()

        confidence = float(
            ocr_data["conf"][index]
        )

        if not text or confidence < 0:

            continue

        block_number = ocr_data["block_num"][index]

        paragraph_number = (
            ocr_data["par_num"][index]
        )

        line_number = ocr_data["line_num"][index]

        bounding_box = convert_bounding_box(
            left=ocr_data["left"][index],
            top=ocr_data["top"][index],
            width=ocr_data["width"][index],
            height=ocr_data["height"][index],
            render_metadata=render_metadata
        )

        block_key = (
            block_number,
            paragraph_number
        )

        grouped_blocks[block_key][line_number].append({
            "text": text,
            "confidence": round(confidence, 2),
            "bounding_box": bounding_box,
            "font_name": None,
            "font_size": None,
            "is_bold": None,
            "is_italic": None,
            "color": None
        })

    content_blocks = []

    global_line_number = 0

    for block_index, lines in enumerate(
        grouped_blocks.values(),
        start=1
    ):

        block_lines = []

        block_confidences = []

        line_start = global_line_number + 1

        for words in lines.values():

            global_line_number += 1

            line_text = " ".join(
                word["text"]
                for word in words
            )

            confidences = [
                word["confidence"]
                for word in words
            ]

            block_confidences.extend(
                confidences
            )

            block_lines.append({
                "line_number": global_line_number,
                "text": line_text,
                "bounding_box": merge_bounding_boxes([
                    word["bounding_box"]
                    for word in words
                ]),
                "ocr_confidence": round(
                    mean(confidences), 2
                ),
                "spans": words
            })

        block_text = "\n".join(
            line["text"]
            for line in block_lines
        )

        content_blocks.append({
            "block_id": (
                f"p{page_number}_ocr_b{block_index}"
            ),
            "text": block_text,
            "metadata": {
                "page_number": page_number,
                "line_start": line_start,
                "line_end": global_line_number,
                "bounding_box": merge_bounding_boxes([
                    line["bounding_box"]
                    for line in block_lines
                ]),
                "content_type": "unclassified_text",
                "heading": None,
                "subheading": None,
                "heading_path": [],
                "language": None,
                "extraction_method": "ocr",
                "ocr_confidence": round(
                    mean(block_confidences), 2
                ),
                "character_count": len(block_text),
                "word_count": len(block_text.split())
            },
            "lines": block_lines
        })

    return content_blocks


# --------------------------------------------------
# 7. Main OCR orchestrator
# --------------------------------------------------

def extract_ocr_text(
    pdf_path: str | Path,
    page_analysis: dict
) -> dict:

    start_time = perf_counter()

    page_number = page_analysis["page_number"]

    if not settings.ocr_enabled:

        raise RuntimeError("OCR is disabled")

    logger.info(
        "ocr_extraction_started",
        page_number=page_number
    )

    image, render_metadata = render_pdf_page(
        pdf_path,
        page_number
    )

    processed_image = preprocess_image(image)

    language_result = detect_ocr_language(
        processed_image
    )

    ocr_data = perform_ocr(
        processed_image,
        language_result["ocr_languages"]
    )

    content_blocks = build_ocr_content_blocks(
        ocr_data,
        page_number,
        render_metadata
    )

    full_text = "\n\n".join(
        block["text"]
        for block in content_blocks
    )

    confidences = [
        span["confidence"]
        for block in content_blocks
        for line in block["lines"]
        for span in line["spans"]
    ]

    average_confidence = (
        round(mean(confidences), 2)
        if confidences
        else None
    )

    processing_time_ms = round(
        (perf_counter() - start_time) * 1000,
        2
    )

    warnings = list(language_result["warnings"])

    if not full_text.strip():

        warnings.append(
            "OCR returned no recognizable text"
        )

    if (
        average_confidence is not None
        and average_confidence < 60
    ):

        warnings.append(
            "Low average OCR confidence"
        )

    result = {
        "page_number": page_number,
        "extraction_method": "ocr",
        "text": full_text,
        "content_blocks": content_blocks,
        "heading_candidates": [],
        "ocr_metadata": {
            "engine": "tesseract",
            "detected_script": (
                language_result["detected_script"]
            ),
            "script_confidence": (
                language_result["script_confidence"]
            ),
            "ocr_languages": (
                language_result["ocr_languages"]
            ),
            "language_detection_method": (
                language_result[
                    "language_detection_method"
                ]
            ),
            "average_confidence": average_confidence,
            "suggested_rotation": (
                language_result["suggested_rotation"]
            ),
            "processing_time_ms": processing_time_ms,
            "render_metadata": render_metadata
        },
        "statistics": {
            "block_count": len(content_blocks),
            "line_count": sum(
                len(block["lines"])
                for block in content_blocks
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
        "ocr_extraction_finished",
        page_number=page_number,
        average_confidence=average_confidence,
        character_count=len(full_text),
        processing_time_ms=processing_time_ms,
        status=result["status"]
    )

    return result