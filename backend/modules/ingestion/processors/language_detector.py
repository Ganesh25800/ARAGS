
from collections import Counter
from functools import lru_cache

import structlog
from lingua import LanguageDetectorBuilder

logger = structlog.get_logger(__name__)


MINIMUM_LANGUAGE_CHARACTERS = 20
MINIMUM_BLOCK_CHARACTERS = 100
MINIMUM_LANGUAGE_CONFIDENCE = 0.65
MINIMUM_CONFIDENCE_MARGIN = 0.15
MINIMUM_ALTERNATIVE_LANGUAGE_CONFIDENCE = 0.85
MAXIMUM_DETECTION_CHARACTERS = 10000


@lru_cache(maxsize=1)
def get_language_detector():
    return (
        LanguageDetectorBuilder
        .from_all_languages()
        .with_low_accuracy_mode()
        .build()
    )


def count_alphabetic_characters(text):
    return sum(
        character.isalpha()
        for character in text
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

    return blocks


def get_block_text(block):
    return (
        block.get("normalized_text")
        or block.get("text")
        or ""
    ).strip()


def create_unknown_result(status="unknown"):
    return {
        "language": None,
        "confidence": None,
        "confidence_margin": None,
        "status": status,
    }


def detect_language(text):
    text = (text or "").strip()

    alphabetic_count = (
        count_alphabetic_characters(text)
    )

    if (
        alphabetic_count
        < MINIMUM_LANGUAGE_CHARACTERS
    ):
        return create_unknown_result(
            "insufficient_text"
        )

    detector = get_language_detector()

    scores = (
        detector.compute_language_confidence_values(
            text[:MAXIMUM_DETECTION_CHARACTERS]
        )
    )

    if not scores:
        return create_unknown_result()

    best = scores[0]

    second_confidence = (
        float(scores[1].value)
        if len(scores) > 1
        else 0.0
    )

    confidence = float(best.value)

    confidence_margin = (
        confidence - second_confidence
    )

    language = None

    if (
        confidence >= MINIMUM_LANGUAGE_CONFIDENCE
        and confidence_margin
        >= MINIMUM_CONFIDENCE_MARGIN
    ):
        iso_code = best.language.iso_code_639_1

        if iso_code is not None:
            language = iso_code.name.lower()

    return {
        "language": language,
        "confidence": round(confidence, 4),
        "confidence_margin": round(
            confidence_margin,
            4,
        ),
        "status": (
            "detected"
            if language
            else "uncertain"
        ),
    }


def is_context_block(block):
    metadata = block.get("metadata", {})

    if metadata.get("excluded_from_indexing"):
        return False

    content_type = metadata.get("content_type")

    if content_type in {
        "marginal_text",
        "empty",
        "table_text",
    }:
        return False

    text = get_block_text(block)

    return (
        count_alphabetic_characters(text)
        >= MINIMUM_LANGUAGE_CHARACTERS
    )


def build_page_context(page):
    blocks = get_page_blocks(page)

    context_parts = []

    for block in blocks:
        if not is_context_block(block):
            continue

        text = get_block_text(block)

        if text:
            context_parts.append(text)

    return "\n".join(context_parts)


def select_block_language(
    block_result,
    page_result,
):
    block_language = block_result.get("language")
    page_language = page_result.get("language")

    if block_language is not None:
        if page_language is None:
            return block_result, "block"

        if block_language == page_language:
            return block_result, "block"

        confidence = (
            block_result.get("confidence")
            or 0.0
        )

        if (
            confidence
            >= MINIMUM_ALTERNATIVE_LANGUAGE_CONFIDENCE
        ):
            return block_result, "block"

    if page_language is not None:
        return page_result, "page_context"

    return block_result, "unknown"


def detect_page_languages(page):
    page_number = page["page_number"]

    blocks = get_page_blocks(page)

    logger.debug(
        "page_language_detection_started",
        page_number=page_number,
        total_blocks=len(blocks),
    )

    page_context = build_page_context(page)

    page_result = detect_language(page_context)

    language_counts = Counter()
    source_counts = Counter()

    unknown_blocks = 0

    for block in blocks:
        metadata = block.setdefault(
            "metadata",
            {},
        )

        text = get_block_text(block)

        alphabetic_count = (
            count_alphabetic_characters(text)
        )

        block_result = create_unknown_result(
            "insufficient_text"
        )

        if alphabetic_count >= MINIMUM_BLOCK_CHARACTERS:
            block_result = detect_language(text)

        selected_result, language_source = (
            select_block_language(
                block_result,
                page_result,
            )
        )

        language = selected_result["language"]

        metadata.update({
            "language": language,
            "language_confidence": (
                selected_result["confidence"]
            ),
            "language_confidence_margin": (
                selected_result["confidence_margin"]
            ),
            "language_source": language_source,
            "language_detection_status": (
                selected_result["status"]
            ),
        })

        if metadata.get("excluded_from_indexing"):
            continue

        source_counts[language_source] += 1

        if language is None:
            unknown_blocks += 1
            continue

        language_counts[language] += len(text)

    primary_language = page_result["language"]

    if primary_language is None and language_counts:
        primary_language = (
            language_counts.most_common(1)[0][0]
        )

    result = {
        "primary_language": primary_language,
        "confidence": page_result["confidence"],
        "confidence_margin": (
            page_result["confidence_margin"]
        ),
        "languages": dict(language_counts),
        "is_multilingual": (
            len(language_counts) > 1
        ),
        "language_source_distribution": dict(
            source_counts
        ),
        "unknown_blocks": unknown_blocks,
        "detection_version": "2.0",
    }

    logger.debug(
        "page_language_detection_completed",
        page_number=page_number,
        primary_language=primary_language,
        detected_languages=list(language_counts),
        unknown_blocks=unknown_blocks,
    )

    return result


def detect_document_languages(pages):
    logger.info(
        "document_language_detection_started",
        total_pages=len(pages),
    )

    language_counts = Counter()
    page_language_counts = Counter()
    source_counts = Counter()

    unknown_blocks = 0
    unknown_pages = 0

    for page in pages:
        analysis = (
            page.get("language_analysis")
            or {}
        )

        language_counts.update(
            analysis.get("languages", {})
        )

        source_counts.update(
            analysis.get(
                "language_source_distribution",
                {},
            )
        )

        unknown_blocks += analysis.get(
            "unknown_blocks",
            0,
        )

        primary_language = analysis.get(
            "primary_language"
        )

        if primary_language:
            page_language_counts[
                primary_language
            ] += 1

        else:
            unknown_pages += 1

    primary_language = (
        language_counts.most_common(1)[0][0]
        if language_counts
        else None
    )

    result = {
        "primary_language": primary_language,
        "languages": dict(language_counts),
        "page_language_distribution": dict(
            page_language_counts
        ),
        "language_source_distribution": dict(
            source_counts
        ),
        "is_multilingual": (
            len(language_counts) > 1
        ),
        "unknown_blocks": unknown_blocks,
        "unknown_pages": unknown_pages,
        "detection_version": "2.0",
    }

    logger.info(
        "document_language_detection_completed",
        primary_language=primary_language,
        detected_languages=list(language_counts),
        unknown_pages=unknown_pages,
        unknown_blocks=unknown_blocks,
    )

    return result
