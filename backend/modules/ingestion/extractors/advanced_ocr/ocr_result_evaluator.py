from core.config import get_settings


settings = get_settings()


def get_ocr_confidence(result: dict | None) -> float:

    if not result:
        return 0.0

    confidence = result.get(
        "ocr_metadata", {}
    ).get("average_confidence")

    return float(confidence) if confidence is not None else 0.0


def identify_low_confidence_pages(
    processed_pages: list[dict]
) -> list[dict]:

    selected_pages = []

    for page in processed_pages:

        if "full_page_ocr" not in page.get(
            "recommended_treatments", []
        ):
            continue

        original_result = (
            page.get("content", {}).get("ocr_text")
            or {}
        )

        quality = evaluate_ocr_quality(original_result)

        page["ocr_quality"] = quality

        if quality["quality_status"] == "acceptable":
            continue

        selected_pages.append({
            "page_number": page["page_number"],
            "original_confidence": quality[
                "average_confidence"
            ],
            "original_ocr_result": original_result,
            "original_quality": quality,
            "reason": quality["issues"]
        })

    return selected_pages


def is_better_ocr_result(
    original: dict | None,
    candidate: dict | None
) -> bool:

    if not candidate:
        return False

    candidate_text = candidate.get("text", "").strip()

    if not candidate_text:
        return False

    original_text = (
        original.get("text", "").strip()
        if original
        else ""
    )

    if not original_text:
        return True

    original_confidence = get_ocr_confidence(original)

    candidate_confidence = get_ocr_confidence(candidate)

    original_length = len(original_text)

    candidate_length = len(candidate_text)

    coverage_ratio = (
        candidate_length / original_length
    )

    # Prevent selecting a result that loses
    # a significant amount of existing text.
    if coverage_ratio < 0.85:
        return False

    return candidate_confidence > original_confidence


def merge_ocr_results(
    processed_pages: list[dict],
    advanced_results: list[dict]
) -> list[dict]:

    advanced_by_page = {
        result["page_number"]: result
        for result in advanced_results
    }

    for page in processed_pages:

        page_number = page["page_number"]

        if page_number not in advanced_by_page:
            continue

        advanced_result = advanced_by_page[page_number]

        original_result = (
            page["content"].get("ocr_text") or {}
        )

        original_quality = evaluate_ocr_quality(
            original_result
        )

        selection = advanced_result.get("selection")

        if selection is None:

            page["ocr_quality"] = original_quality

            page["ocr_processing"] = {
                "advanced_processing_applied": True,
                "status": "failed",
                "original_confidence": original_quality[
                    "average_confidence"
                ],
                "final_confidence": original_quality[
                    "average_confidence"
                ],
                "improved": False,
                "quality_status": original_quality[
                    "quality_status"
                ],
                "error_type": advanced_result.get(
                    "error_type"
                )
            }

            page["warnings"].append(
                "Secondary OCR processing failed"
            )

            continue

        selected_result = selection["selected_result"]
        selected_quality = selection["selected_quality"]

        page["content"]["ocr_text"] = selected_result
        page["ocr_quality"] = selected_quality

        page["ocr_processing"] = {
            "advanced_processing_applied": True,
            "status": "processed",
            "original_engine": original_quality["engine"],
            "selected_engine": selection["selected_engine"],
            "original_confidence": original_quality[
                "average_confidence"
            ],
            "final_confidence": selected_quality[
                "average_confidence"
            ],
            "improved": selection["candidate_selected"],
            "candidate_selected": selection[
                "candidate_selected"
            ],
            "selection_reason": selection[
                "selection_reason"
            ],
            "quality_status": selection["quality_status"],
            "original_quality": selection[
                "original_quality"
            ],
            "candidate_quality": selection[
                "candidate_quality"
            ]
        }

        # Preserve both OCR outputs for later verification.
        page["ocr_alternative"] = (
            original_result
            if selection["candidate_selected"]
            else advanced_result["candidate_result"]
        )

        if selected_result.get("text", "").strip():

            if "full_page_ocr" in page["pending_treatments"]:
                page["pending_treatments"].remove(
                    "full_page_ocr"
                )

            if "full_page_ocr" not in page["completed_treatments"]:
                page["completed_treatments"].append(
                    "full_page_ocr"
                )

        if selected_quality["quality_status"] != "acceptable":

            page["warnings"].append(
                "Final OCR extraction requires quality review"
            )

        if not page["pending_treatments"]:
            page["status"] = "completed"

        elif page["completed_treatments"]:
            page["status"] = "partially_processed"

        else:
            page["status"] = "pending_extraction"

    return sorted(
        processed_pages,
        key=lambda page: page["page_number"]
    )

import math

from core.config import get_settings

settings = get_settings()


def evaluate_ocr_quality(result: dict) -> dict:

    text = result.get("text", "").strip()
    blocks = result.get("content_blocks", [])
    metadata = result.get("ocr_metadata", {})

    confidence = metadata.get("average_confidence")
    engine = metadata.get("engine", "unknown")

    threshold = settings.ocr_confidence_threshold

    scores = []

    for block in blocks:
        for line in block.get("lines", []):
            for span in line.get("spans", []):

                score = span.get("confidence")

                if score is None:
                    continue

                score = float(score)

                if math.isfinite(score) and 0 <= score <= 100:
                    scores.append(score)

    low_confidence_count = sum(
        score < threshold
        for score in scores
    )

    low_confidence_ratio = (
        low_confidence_count / len(scores)
        if scores else None
    )

    issues = []

    if not text:
        issues.append("empty_text")

    if not scores:
        issues.append("missing_confidence_scores")

    if confidence is None:
        issues.append("missing_average_confidence")

    elif (
        not math.isfinite(float(confidence))
        or not 0 <= float(confidence) <= 100
    ):
        issues.append("invalid_average_confidence")

    elif float(confidence) < threshold:
        issues.append("low_average_confidence")

    if (
        low_confidence_ratio is not None
        and low_confidence_ratio > 0.25
    ):
        issues.append("high_low_confidence_ratio")

    if not text:
        quality_status = "failed"

    elif issues:
        quality_status = "needs_review"

    else:
        quality_status = "acceptable"

    return {
        "engine": engine,
        "quality_status": quality_status,
        "average_confidence": confidence,
        "confidence_threshold": threshold,
        "confidence_granularity": metadata.get(
            "confidence_granularity", "word"
        ),
        "character_count": len(text),
        "word_count": len(text.split()),
        "block_count": len(blocks),
        "total_confidence_units": len(scores),
        "low_confidence_count": low_confidence_count,
        "low_confidence_ratio": (
            round(low_confidence_ratio, 4)
            if low_confidence_ratio is not None
            else None
        ),
        "issues": issues
    }

def select_best_ocr_result(
    original_result: dict,
    candidate_result: dict
) -> dict:

    original_quality = evaluate_ocr_quality(
        original_result
    )

    candidate_quality = evaluate_ocr_quality(
        candidate_result
    )

    original_chars = original_quality["character_count"]
    candidate_chars = candidate_quality["character_count"]

    coverage_ratio = (
        candidate_chars / original_chars
        if original_chars > 0
        else None
    )

    selected_result = original_result
    reason = "original_retained"

    if candidate_quality["quality_status"] == "failed":

        reason = "candidate_extraction_failed"

    elif original_quality["quality_status"] == "failed":

        selected_result = candidate_result
        reason = "candidate_recovered_missing_text"

    elif coverage_ratio is not None and coverage_ratio < 0.85:

        reason = "candidate_has_insufficient_text_coverage"

    elif original_quality["quality_status"] == "acceptable":

        reason = "original_quality_acceptable"

    elif candidate_quality["quality_status"] == "acceptable":

        selected_result = candidate_result
        reason = "candidate_passed_quality_checks"

    else:

        reason = "both_results_require_review"

    selected_quality = evaluate_ocr_quality(
        selected_result
    )

    return {
        "selected_result": selected_result,
        "selected_engine": selected_quality["engine"],
        "quality_status": selected_quality["quality_status"],
        "candidate_selected": (
            selected_result is candidate_result
        ),
        "selection_reason": reason,
        "character_coverage_ratio": (
            round(coverage_ratio, 4)
            if coverage_ratio is not None
            else None
        ),
        "original_quality": original_quality,
        "candidate_quality": candidate_quality,
        "selected_quality": selected_quality
    }