import json

from pathlib import Path

from backend.modules.ingestion.extractors.advanced_ocr.ocr_result_evaluator import (
    evaluate_ocr_quality,
)


def main():

    result = json.loads(
        Path("advanced_paddle_ocr_test.json").read_text(
            encoding="utf-8"
        )
    )

    evaluation = evaluate_ocr_quality(result)

    print(
        json.dumps(
            evaluation,
            indent=4,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()