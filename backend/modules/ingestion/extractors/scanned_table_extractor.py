import cv2
import numpy as np
import pymupdf


def collect_ocr_regions(ocr_result: dict) -> list[dict]:

    regions = []

    for block in ocr_result.get("content_blocks", []):

        for line in block.get("lines", []):

            for span in line.get("spans", []):

                if span.get("bounding_box"):

                    regions.append({
                        "text": span["text"],
                        "bounding_box": span["bounding_box"],
                        "confidence": span.get("confidence")
                    })

    return regions


def extract_scanned_tables(
    page,
    ocr_result: dict,
    dpi: int = 200
) -> list[dict]:

    pixmap = page.get_pixmap(
        dpi=dpi,
        colorspace=pymupdf.csGRAY,
        alpha=False
    )

    gray = np.frombuffer(
        pixmap.samples,
        dtype=np.uint8
    ).reshape(pixmap.height, pixmap.width)

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15
    )

    height, width = gray.shape

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(20, width // 35), 1)
    )

    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, max(20, height // 35))
    )

    horizontal = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        horizontal_kernel
    )

    vertical = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        vertical_kernel
    )

    grid = cv2.bitwise_or(horizontal, vertical)

    contours, _ = cv2.findContours(
        grid,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    scale_x = page.rect.width / width
    scale_y = page.rect.height / height

    regions = collect_ocr_regions(ocr_result)

    results = []

    def to_pdf_bbox(x1, y1, x2, y2):

        rect = pymupdf.Rect(
            x1 * scale_x,
            y1 * scale_y,
            x2 * scale_x,
            y2 * scale_y
        )

        rect = rect * page.derotation_matrix

        return [round(value, 3) for value in rect]

    def group_positions(values, tolerance=5):

        groups = []

        for value in sorted(values):

            if not groups or value - groups[-1][-1] > tolerance:
                groups.append([value])
            else:
                groups[-1].append(value)

        return [
            round(sum(group) / len(group))
            for group in groups
        ]

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        if w < width * 0.15 or h < height * 0.04:
            continue

        horizontal_roi = horizontal[y:y+h, x:x+w]
        vertical_roi = vertical[y:y+h, x:x+w]

        row_positions = np.where(
            np.count_nonzero(
                horizontal_roi, axis=1
            ) > w * 0.4
        )[0]

        column_positions = np.where(
            np.count_nonzero(
                vertical_roi, axis=0
            ) > h * 0.4
        )[0]

        row_lines = group_positions(row_positions)
        column_lines = group_positions(column_positions)

        if len(row_lines) < 3 or len(column_lines) < 3:
            continue

        rows = []
        cells = []

        for row_index in range(len(row_lines) - 1):

            row = []

            for column_index in range(len(column_lines) - 1):

                bbox = to_pdf_bbox(
                    x + column_lines[column_index],
                    y + row_lines[row_index],
                    x + column_lines[column_index + 1],
                    y + row_lines[row_index + 1]
                )

                matched_regions = []

                for region in regions:

                    rx1, ry1, rx2, ry2 = region[
                        "bounding_box"
                    ]

                    center_x = (rx1 + rx2) / 2
                    center_y = (ry1 + ry2) / 2

                    if (
                        bbox[0] <= center_x < bbox[2]
                        and bbox[1] <= center_y < bbox[3]
                    ):
                        matched_regions.append(region)

                matched_regions.sort(
                    key=lambda item: (
                        item["bounding_box"][1],
                        item["bounding_box"][0]
                    )
                )

                text = " ".join(
                    item["text"]
                    for item in matched_regions
                )

                scores = [
                    item["confidence"]
                    for item in matched_regions
                    if item["confidence"] is not None
                ]

                row.append(text)

                cells.append({
                    "row_index": row_index,
                    "column_index": column_index,
                    "text": text,
                    "bounding_box": bbox,
                    "ocr_confidence": (
                        round(sum(scores) / len(scores), 2)
                        if scores else None
                    )
                })

            rows.append(row)

        results.append({
            "table_id": (
                f"p{page.number + 1}_scan_t{len(results) + 1}"
            ),
            "page_number": page.number + 1,
            "content_type": "table",
            "extraction_method": "scanned_grid",
            "bounding_box": to_pdf_bbox(
                x, y, x + w, y + h
            ),
            "row_count": len(rows),
            "column_count": len(column_lines) - 1,
            "headers": None,
            "rows": rows,
            "cells": cells,
            "quality_status": "needs_review"
        })

    return results