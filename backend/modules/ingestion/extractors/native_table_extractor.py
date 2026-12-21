import pymupdf


def extract_native_tables(page) -> list[dict]:

    results = []

    for index, table in enumerate(
        page.find_tables().tables, start=1
    ):

        rows = table.extract()

        cells = []

        for row_index, row in enumerate(table.rows):

            for column_index, bbox in enumerate(row.cells):

                value = (
                    rows[row_index][column_index]
                    if row_index < len(rows)
                    and column_index < len(rows[row_index])
                    else None
                )

                cells.append({
                    "row_index": row_index,
                    "column_index": column_index,
                    "text": value,
                    "bounding_box": (
                        list(bbox) if bbox else None
                    )
                })

        results.append({
            "table_id": f"p{page.number + 1}_t{index}",
            "page_number": page.number + 1,
            "extraction_method": "native",
            "content_type": "table",
            "bounding_box": list(table.bbox),
            "row_count": table.row_count,
            "column_count": table.col_count,
            "headers": list(table.header.names),
            "external_header": table.header.external,
            "rows": rows,
            "cells": cells,
            "markdown": table.to_markdown(),
            "quality_status": "unverified"
        })

    return results