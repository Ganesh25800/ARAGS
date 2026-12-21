import pymupdf


def serialize_graphics_value(value):

    if isinstance(
        value,
        (pymupdf.Rect, pymupdf.Point, pymupdf.Quad)
    ):

        return [
            serialize_graphics_value(item)
            for item in value
        ]

    if isinstance(value, (list, tuple)):

        return [
            serialize_graphics_value(item)
            for item in value
        ]

    if isinstance(value, dict):

        return {
            key: serialize_graphics_value(item)
            for key, item in value.items()
        }

    return value


def extract_vector_graphics(page) -> list[dict]:

    results = []

    for index, drawing in enumerate(
        page.get_drawings(),
        start=1
    ):

        results.append({
            "graphic_id": (
                f"p{page.number + 1}_graphic{index}"
            ),
            "page_number": page.number + 1,
            "content_type": "vector_graphic",
            "drawing_type": drawing.get("type"),
            "bounding_box": serialize_graphics_value(
                drawing.get("rect")
            ),
            "stroke_color": serialize_graphics_value(
                drawing.get("color")
            ),
            "fill_color": serialize_graphics_value(
                drawing.get("fill")
            ),
            "stroke_width": drawing.get("width"),
            "stroke_opacity": drawing.get(
                "stroke_opacity"
            ),
            "fill_opacity": drawing.get(
                "fill_opacity"
            ),
            "commands": serialize_graphics_value(
                drawing.get("items", [])
            ),
            "semantic_type": "unclassified"
        })

    return results