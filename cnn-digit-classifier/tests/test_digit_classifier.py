import unittest

import numpy as np
from PIL import Image, ImageDraw

from digit_classifier import preprocess_image


class PreprocessImageTests(unittest.TestCase):
    def test_normalizes_light_and_dark_backgrounds_consistently(self):
        light_background = Image.new("L", (80, 80), 255)
        ImageDraw.Draw(light_background).line((20, 10, 55, 68), fill=0, width=8)
        dark_background = Image.eval(light_background, lambda pixel: 255 - pixel)

        light_result = preprocess_image(light_background)
        dark_result = preprocess_image(dark_background)

        self.assertEqual(light_result.shape, (28, 28, 1))
        np.testing.assert_array_equal(light_result, dark_result)
        self.assertGreater(int(light_result.max()), 0)

    def test_rejects_an_image_without_a_visible_digit(self):
        with self.assertRaisesRegex(ValueError, "No digit was detected"):
            preprocess_image(Image.new("L", (32, 32), 255))


if __name__ == "__main__":
    unittest.main()
