import hashlib
from pathlib import Path


def extract_page_images(
    document,
    page,
    output_directory: str | Path
) -> list[dict]:

    output_directory = Path(output_directory)

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    for index, image_info in enumerate(
        page.get_image_info(xrefs=True),
        start=1
    ):

        xref = image_info.get("xref", 0)

        image_id = f"p{page.number + 1}_img{index}"

        result = {
            "image_id": image_id,
            "page_number": page.number + 1,
            "content_type": "image",
            "xref": xref,
            "width": image_info.get("width"),
            "height": image_info.get("height"),
            "bounding_box": list(image_info["bbox"]),
            "file_path": None,
            "checksum_sha256": None,
            "status": "metadata_only"
        }

        if xref > 0:

            extracted = document.extract_image(xref)

            if extracted:

                image_bytes = extracted["image"]

                checksum = hashlib.sha256(
                    image_bytes
                ).hexdigest()

                extension = extracted["ext"]

                image_path = (
                    output_directory
                    / f"{checksum}.{extension}"
                )

                if not image_path.exists():
                    image_path.write_bytes(image_bytes)

                result.update({
                    "file_path": str(image_path),
                    "checksum_sha256": checksum,
                    "file_size_bytes": len(image_bytes),
                    "format": extension,
                    "status": "extracted"
                })

        results.append(result)

    return results