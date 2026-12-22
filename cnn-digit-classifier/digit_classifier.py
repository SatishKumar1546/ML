from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps


IMAGE_SIZE = 28
DIGIT_SIZE = 20
CLASS_NAMES = tuple(str(digit) for digit in range(10))


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Convert a digit image to a centered, MNIST-like 28x28 grayscale array."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        image = Image.alpha_composite(background, rgba)
    grayscale = ImageOps.grayscale(image)
    pixels = np.asarray(grayscale, dtype=np.uint8)
    if pixels.size == 0:
        raise ValueError("The uploaded image is empty.")

    border = np.concatenate(
        (pixels[0, :], pixels[-1, :], pixels[:, 0], pixels[:, -1])
    )
    if float(np.median(border)) > 127:
        pixels = 255 - pixels

    foreground = pixels > 24
    rows, columns = np.nonzero(foreground)
    if rows.size == 0:
        raise ValueError("No digit was detected. Try a clearer image with stronger contrast.")

    top, bottom = int(rows.min()), int(rows.max()) + 1
    left, right = int(columns.min()), int(columns.max()) + 1
    digit = Image.fromarray(pixels[top:bottom, left:right])
    scale = DIGIT_SIZE / max(digit.size)
    size = (max(1, round(digit.width * scale)), max(1, round(digit.height * scale)))
    digit = digit.resize(size, Image.Resampling.LANCZOS)

    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    offset = ((IMAGE_SIZE - digit.width) // 2, (IMAGE_SIZE - digit.height) // 2)
    canvas.paste(digit, offset)
    return np.asarray(canvas, dtype=np.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE, 1)


def predict_digit(model, image: Image.Image) -> tuple[str, float, list[tuple[str, float]]]:
    """Return the most likely digit, its confidence, and the top three predictions."""
    prepared = preprocess_image(image)
    probabilities = np.asarray(model.predict(prepared[None, ...], verbose=0))[0]
    top_indices = np.argsort(probabilities)[::-1][:3]
    top_predictions = [
        (CLASS_NAMES[int(index)], float(probabilities[index]))
        for index in top_indices
    ]
    digit, confidence = top_predictions[0]
    return digit, confidence, top_predictions
