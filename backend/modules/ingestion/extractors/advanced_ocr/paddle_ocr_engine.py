from functools import lru_cache
from time import perf_counter

import numpy as np
import structlog

from PIL import Image

from core.config import get_settings


logger = structlog.get_logger(__name__)

settings = get_settings()


@lru_cache(maxsize=1)
def get_paddle_ocr_engine():

    from paddleocr import PaddleOCR

    start_time = perf_counter()

    logger.info("paddle_ocr_model_loading")

    engine = PaddleOCR(
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="en_PP-OCRv5_mobile_rec",

        device="cpu",

        cpu_threads=1,

        enable_mkldnn=False,

        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,

        text_det_limit_side_len=1280,
        text_det_limit_type="max",

        text_recognition_batch_size=4,
        text_rec_score_thresh=0.0
    )

    logger.info(
        "paddle_ocr_model_loaded",
        loading_time_ms=round(
            (perf_counter() - start_time) * 1000,
            2
        )
    )

    return engine


def perform_paddle_ocr(
    image: Image.Image
) -> dict:

    engine = get_paddle_ocr_engine()

    start_time = perf_counter()

    # PaddleOCR expects a BGR NumPy image.
    image_array = np.asarray(
        image.convert("RGB")
    )

    image_array = np.ascontiguousarray(
        image_array[:, :, ::-1]
    )

    predictions = engine.predict(image_array)

    extracted_lines = []

    for prediction in predictions:

        result = prediction.json["res"]

        texts = result["rec_texts"]
        scores = result["rec_scores"]
        polygons = result["rec_polys"]

        for text, score, polygon in zip(
            texts,
            scores,
            polygons,
            strict=True
        ):

            text = str(text).strip()

            if not text:
                continue

            points = np.asarray(
                polygon,
                dtype=np.float32
            )

            extracted_lines.append({
                "text": text,
                "confidence": round(
                    float(score) * 100,
                    2
                ),
                "polygon": points.tolist(),
                "bounding_box_pixels": [
                    float(points[:, 0].min()),
                    float(points[:, 1].min()),
                    float(points[:, 0].max()),
                    float(points[:, 1].max())
                ]
            })

    processing_time_ms = round(
        (perf_counter() - start_time) * 1000,
        2
    )

    return {
        "engine": "paddleocr",
        "model": "PP-OCRv5",
        "language": settings.ocr_paddle_language,
        "lines": extracted_lines,
        "processing_time_ms": processing_time_ms
    }