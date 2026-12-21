import cv2
import numpy as np

from PIL import Image


def normalize_background(image: np.ndarray) -> np.ndarray:

    background = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=30
    )

    background = np.maximum(background, 1)

    return cv2.divide(
        image,
        background,
        scale=255
    )


def enhance_contrast(image: np.ndarray) -> np.ndarray:

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(image)


def denoise_image(image: np.ndarray) -> np.ndarray:

    return cv2.fastNlMeansDenoising(
        image,
        None,
        h=10,
        templateWindowSize=7,
        searchWindowSize=21
    )


def sharpen_image(image: np.ndarray) -> np.ndarray:

    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=1.0
    )

    return cv2.addWeighted(
        image,
        1.5,
        blurred,
        -0.5,
        0
    )


def adaptive_thresholding(
    image: np.ndarray
) -> np.ndarray:

    return cv2.adaptiveThreshold(
        image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )


def preprocess_advanced_image(
    image: Image.Image,
    treatments: list[str]
) -> Image.Image:

    processed_image = np.array(
        image.convert("L")
    )

    treatment_functions = {
        "background_normalization": normalize_background,
        "denoising": denoise_image,
        "contrast_enhancement": enhance_contrast,
        "sharpening": sharpen_image,
        "adaptive_thresholding": adaptive_thresholding
    }

    for treatment in treatments:

        function = treatment_functions.get(treatment)

        if function is None:

            raise ValueError(
                f"Unsupported image treatment: {treatment}"
            )

        processed_image = function(processed_image)

    return Image.fromarray(processed_image)