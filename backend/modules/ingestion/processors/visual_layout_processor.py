from statistics import median


def get_page_blocks(page: dict) -> list[dict]:

    content = page.get("content", {})

    blocks = []

    for source in ("native_text", "ocr_text"):

        result = content.get(source) or {}

        blocks.extend(
            result.get("content_blocks", [])
        )

    return blocks


def reconstruct_visual_layout(page: dict) -> dict:

    blocks = get_page_blocks(page)

    width = page["dimensions"]["width_points"]
    height = page["dimensions"]["height_points"]

    if page["dimensions"].get("rotation") in (90, 270):
        width, height = height, width

    valid_blocks = [
        block for block in blocks
        if block["metadata"].get("bounding_box")
    ]

    header_blocks = []
    footer_blocks = []
    body_blocks = []

    for block in valid_blocks:

        bbox = block["metadata"]["bounding_box"]

        if bbox[3] <= height * 0.08:

            header_blocks.append(block)

        elif bbox[1] >= height * 0.92:

            footer_blocks.append(block)

        else:

            body_blocks.append(block)

    left_blocks = []
    right_blocks = []
    spanning_blocks = []

    for block in body_blocks:

        x1, _, x2, _ = block["metadata"][
            "bounding_box"
        ]

        if x2 <= width * 0.52:

            left_blocks.append(block)

        elif x1 >= width * 0.48:

            right_blocks.append(block)

        else:

            spanning_blocks.append(block)

    multi_column = (
        len(left_blocks) >= 3
        and len(right_blocks) >= 3
    )

    if multi_column:

        left_centers = [
            block["metadata"]["bounding_box"][1]
            for block in left_blocks
        ]

        right_centers = [
            block["metadata"]["bounding_box"][1]
            for block in right_blocks
        ]

        multi_column = (
            abs(
                median(left_centers)
                - median(right_centers)
            ) < height * 0.25
        )

    def spatial_key(block):

        bbox = block["metadata"]["bounding_box"]

        return bbox[1], bbox[0]

    def order_body(blocks):

        if not multi_column:
            return sorted(blocks, key=spatial_key)

        remaining = list(blocks)
        ordered = []

        for spanning in sorted(
            spanning_blocks,
            key=spatial_key
        ):

            boundary = spanning["metadata"][
                "bounding_box"
            ][1]

            preceding = [
                block for block in remaining
                if block is not spanning
                and block["metadata"][
                    "bounding_box"
                ][1] < boundary
            ]

            ordered.extend(
                sorted(
                    preceding,
                    key=lambda block: (
                        block["metadata"][
                            "bounding_box"
                        ][0] >= width * 0.48,
                        *spatial_key(block)
                    )
                )
            )

            ordered.append(spanning)

            removed_ids = {
                id(block)
                for block in preceding + [spanning]
            }

            remaining = [
                block for block in remaining
                if id(block) not in removed_ids
            ]

        ordered.extend(
            sorted(
                remaining,
                key=lambda block: (
                    block["metadata"][
                        "bounding_box"
                    ][0] >= width * 0.48,
                    *spatial_key(block)
                )
            )
        )

        return ordered

    ordered_blocks = (
        sorted(header_blocks, key=spatial_key)
        + order_body(body_blocks)
        + sorted(footer_blocks, key=spatial_key)
    )

    for index, block in enumerate(
        ordered_blocks,
        start=1
    ):

        block["metadata"]["reading_order"] = index

    return {
        "page_number": page["page_number"],
        "layout_type": (
            "multi_column"
            if multi_column
            else "single_column"
        ),
        "column_count": 2 if multi_column else 1,
        "reading_order": [
            block["block_id"]
            for block in ordered_blocks
        ],
        "header_candidates": [
            block["block_id"]
            for block in header_blocks
        ],
        "footer_candidates": [
            block["block_id"]
            for block in footer_blocks
        ],
        "body_blocks": [
            block["block_id"]
            for block in body_blocks
        ],
        "quality_status": "heuristic"
    }