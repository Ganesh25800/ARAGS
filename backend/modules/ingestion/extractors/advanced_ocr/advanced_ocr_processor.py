from pathlib import Path
from statistics import mean
from time import perf_counter

import structlog

from core.config import get_settings

from modules.ingestion.extractors.ocr_extractor import (
    render_pdf_page,
    perform_ocr,
    build_ocr_content_blocks,
    get_available_languages
)

from modules.ingestion.extractors.advanced_ocr.ocr_result_evaluator import (
    select_best_ocr_result,
)

from modules.ingestion.extractors.advanced_ocr.image_quality_analyzer import (
    analyze_image_quality
)

from modules.ingestion.extractors.advanced_ocr.image_preprocessor import (
    preprocess_advanced_image
)

from modules.ingestion.extractors.advanced_ocr.ocr_result_evaluator import (
    get_ocr_confidence,
    is_better_ocr_result
)

from time import perf_counter

from modules.ingestion.extractors.ocr_extractor import (
    render_pdf_page,
)

from modules.ingestion.extractors.advanced_ocr.paddle_ocr_engine import (
    perform_paddle_ocr,
)

from modules.ingestion.extractors.advanced_ocr.ocr_output_converter import (
    convert_paddle_ocr_result,
)


logger = structlog.get_logger(__name__)

settings = get_settings()


def build_advanced_ocr_result(
    ocr_data: dict,
    page_number: int,
    render_metadata: dict,
    languages: str,
    treatments: list[str],
    processing_time_ms: float
) -> dict:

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

    warnings = []

    if not full_text.strip():

        warnings.append(
            "Advanced OCR returned no recognizable text"
        )

    elif average_confidence < settings.ocr_confidence_threshold:

        warnings.append(
            "Advanced OCR confidence below threshold"
        )

    return {
        "page_number": page_number,
        "extraction_method": "ocr",
        "text": full_text,
        "content_blocks": content_blocks,
        "heading_candidates": [],
        "ocr_metadata": {
            "engine": "tesseract",
            "processing_mode": "advanced",
            "ocr_languages": languages,
            "detected_script": None,
            "script_confidence": None,
            "language_detection_method": "retry_language_selection",
            "average_confidence": average_confidence,
            "suggested_rotation": None,
            "applied_treatments": treatments,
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


def process_advanced_ocr_page(
    pdf_path: str | Path,
    selected_page: dict
) -> dict:

    page_number = selected_page["page_number"]

    original_result = selected_page["original_ocr_result"]

    best_result = original_result

    attempts = []

    logger.info(
        "advanced_ocr_page_started",
        page_number=page_number,
        original_confidence=selected_page[
            "original_confidence"
        ]
    )

    image, render_metadata = render_pdf_page(
        pdf_path,
        page_number
    )

    image_quality = analyze_image_quality(image)

    recommended = image_quality[
        "recommended_treatments"
    ]

    default_language = settings.ocr_default_language

    original_languages = (
        original_result.get("ocr_metadata", {}).get(
            "ocr_languages",
            default_language
        )
        if original_result
        else default_language
    )

    available_languages = get_available_languages()

    original_languages = "+".join(
        language
        for language in original_languages.split("+")
        if language in available_languages
    ) or default_language

    # Each attempt starts from the original image.
    strategies = [
        {
            "name": "quality_based_processing",
            "treatments": recommended or [
                "contrast_enhancement"
            ],
            "languages": original_languages
        },
        {
            "name": "background_and_contrast_recovery",
            "treatments": [
                "background_normalization",
                "denoising",
                "contrast_enhancement",
                "sharpening"
            ],
            "languages": default_language
        },
        {
            "name": "adaptive_binarization",
            "treatments": [
                "background_normalization",
                "denoising",
                "adaptive_thresholding"
            ],
            "languages": original_languages
        }
    ]

    max_attempts = settings.ocr_max_advanced_attempts

    for attempt_number, strategy in enumerate(
        strategies[:max_attempts],
        start=1
    ):

        start_time = perf_counter()

        try:

            processed_image = preprocess_advanced_image(
                image,
                strategy["treatments"]
            )

            ocr_data = perform_ocr(
                processed_image,
                strategy["languages"]
            )

            processing_time_ms = round(
                (perf_counter() - start_time) * 1000,
                2
            )

            candidate = build_advanced_ocr_result(
                ocr_data=ocr_data,
                page_number=page_number,
                render_metadata=render_metadata,
                languages=strategy["languages"],
                treatments=strategy["treatments"],
                processing_time_ms=processing_time_ms
            )

            candidate_confidence = get_ocr_confidence(
                candidate
            )

            improved = is_better_ocr_result(
                best_result,
                candidate
            )

            if improved:

                best_result = candidate

            attempts.append({
                "attempt_number": attempt_number,
                "strategy": strategy["name"],
                "languages": strategy["languages"],
                "treatments": strategy["treatments"],
                "confidence": candidate_confidence,
                "character_count": len(candidate["text"]),
                "processing_time_ms": processing_time_ms,
                "improved": improved,
                "status": candidate["status"]
            })

            logger.info(
                "advanced_ocr_attempt_completed",
                page_number=page_number,
                attempt_number=attempt_number,
                confidence=candidate_confidence,
                improved=improved
            )

            # Stop once an acceptable result is obtained.
            if (
                best_result
                and best_result.get("text", "").strip()
                and get_ocr_confidence(best_result)
                >= settings.ocr_confidence_threshold
            ):

                break

        except Exception as error:

            attempts.append({
                "attempt_number": attempt_number,
                "strategy": strategy["name"],
                "status": "failed",
                "error_type": type(error).__name__
            })

            logger.error(
                "advanced_ocr_attempt_failed",
                page_number=page_number,
                attempt_number=attempt_number,
                error_type=type(error).__name__
            )

    logger.info(
        "advanced_ocr_page_completed",
        page_number=page_number,
        original_confidence=selected_page[
            "original_confidence"
        ],
        final_confidence=get_ocr_confidence(best_result),
        attempts=len(attempts)
    )

    return {
        "page_number": page_number,
        "ocr_result": best_result,
        "image_quality": image_quality,
        "attempts": attempts
    }


def start_advanced_ocr(
    pdf_path,
    selected_pages: list[dict]
) -> list[dict]:

    advanced_results = []

    logger.info(
        "advanced_ocr_pipeline_started",
        selected_pages=len(selected_pages)
    )

    for page in selected_pages:

        page_number = page["page_number"]
        original_result = page["original_ocr_result"]

        try:

            candidate_result = process_paddle_ocr_page(
                pdf_path=pdf_path,
                page_number=page_number
            )

            selection = select_best_ocr_result(
                original_result=original_result,
                candidate_result=candidate_result
            )

            advanced_results.append({
                "page_number": page_number,
                "status": "processed",
                "selection": selection,
                "candidate_result": candidate_result
            })

            logger.info(
                "advanced_ocr_page_processed",
                page_number=page_number,
                selected_engine=selection[
                    "selected_engine"
                ],
                quality_status=selection[
                    "quality_status"
                ],
                selection_reason=selection[
                    "selection_reason"
                ]
            )

        except Exception as error:

            logger.error(
                "advanced_ocr_page_failed",
                page_number=page_number,
                error_type=type(error).__name__
            )

            advanced_results.append({
                "page_number": page_number,
                "status": "failed",
                "selection": None,
                "candidate_result": None,
                "error_type": type(error).__name__
            })

    logger.info(
        "advanced_ocr_pipeline_finished",
        total_pages=len(advanced_results)
    )

    return advanced_results

def process_paddle_ocr_page(
    pdf_path,
    page_number: int
) -> dict:

    start_time = perf_counter()

    logger.info(
        "advanced_paddle_ocr_started",
        page_number=page_number
    )

    # 1. Render the PDF page.
    image, render_metadata = render_pdf_page(
        pdf_path,
        page_number
    )

    # 2. Analyze image quality.
    image_quality = analyze_image_quality(image)

    # 3. Run PaddleOCR.
    paddle_result = perform_paddle_ocr(image)

    # 4. Convert to our standardized OCR schema.
    converted_result = convert_paddle_ocr_result(
        paddle_result=paddle_result,
        page_number=page_number,
        render_metadata=render_metadata,
        applied_treatments=[]
    )

    # 5. Record total processing time.
    processing_time_ms = round(
        (perf_counter() - start_time) * 1000,
        2
    )

    converted_result["ocr_metadata"].update({
        "image_quality": image_quality,
        "total_processing_time_ms": processing_time_ms
    })

    logger.info(
        "advanced_paddle_ocr_finished",
        page_number=page_number,
        confidence=converted_result[
            "ocr_metadata"
        ]["average_confidence"],
        processing_time_ms=processing_time_ms,
        status=converted_result["status"]
    )

    return converted_result