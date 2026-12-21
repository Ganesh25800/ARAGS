import cv2
import numpy as np

from PIL import Image


def analyze_image_quality(image: Image.Image) -> dict:

    grayscale = np.array(image.convert("L"))

    # Measure image sharpness
    blur_score = float(
        cv2.Laplacian(grayscale, cv2.CV_64F).var()
    )

    # Measure brightness
    brightness = float(np.mean(grayscale))

    # Measure contrast
    contrast = float(np.std(grayscale))

    # Estimate background illumination
    background = cv2.GaussianBlur(
        grayscale,
        (0, 0),
        sigmaX=30
    )

    illumination_variation = float(
        np.std(background)
    )

    # Estimate high-frequency variation
    smoothed = cv2.medianBlur(grayscale, 3)

    noise_score = float(
        np.median(
            np.abs(
                grayscale.astype(np.float32)
                - smoothed.astype(np.float32)
            )
        )
    )

    issues = []
    recommended_treatments = []

    if illumination_variation > 20:

        issues.append("uneven_illumination")
        recommended_treatments.append(
            "background_normalization"
        )

    if brightness < 100:

        issues.append("dark_image")

        if "background_normalization" not in recommended_treatments:
            recommended_treatments.append(
                "background_normalization"
            )

    if noise_score > 5:

        issues.append("possible_image_noise")
        recommended_treatments.append("denoising")

    if contrast < 45:

        issues.append("low_contrast")
        recommended_treatments.append(
            "contrast_enhancement"
        )

    if blur_score < 100:

        issues.append("possible_blur")
        recommended_treatments.append("sharpening")

    return {
        "image_width": image.width,
        "image_height": image.height,
        "metrics": {
            "blur_score": round(blur_score, 2),
            "brightness": round(brightness, 2),
            "contrast": round(contrast, 2),
            "noise_score": round(noise_score, 2),
            "illumination_variation": round(
                illumination_variation, 2
            )
        },
        "detected_issues": issues,
        "recommended_treatments": recommended_treatments
    }