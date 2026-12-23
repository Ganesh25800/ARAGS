import json

from pathlib import Path

from backend.modules.ingestion.extractors.advanced_ocr.ocr_result_evaluator import (
    select_best_ocr_result,
)


def main():

    candidate_result = json.loads(
        Path("advanced_paddle_ocr_test.json").read_text(
            encoding="utf-8"
        )
    )

    # Simulate the original Tesseract result for page 119.
    original_result = {
        "page_number": 119,
        "text": "",
        "content_blocks": [],
        "ocr_metadata": {
            "engine": "tesseract",
            "average_confidence": None
        },
        "status": "no_text_detected"
    }

    selection = select_best_ocr_result(
        original_result=original_result,
        candidate_result=candidate_result
    )

    summary = {
        key: value
        for key, value in selection.items()
        if key != "selected_result"
    }

    print(json.dumps(summary, indent=4))

    assert selection["selected_engine"] == "paddleocr"
    assert selection["candidate_selected"] is True
    assert selection["quality_status"] == "needs_review"

    print("\nAll assertions passed.")


if __name__ == "__main__":
    main()