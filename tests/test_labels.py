import unittest

import numpy as np

from engine.evaluator import _convert_from_color
from utils import convert_whu_labels


class LabelSemanticsTest(unittest.TestCase):
    def test_black_is_255_and_clutter_remains_five(self):
        palette = {(0, 0, 0): 6, (255, 0, 0): 5}
        image = np.array([[[0, 0, 0], [255, 0, 0]]], dtype=np.uint8)
        labels = _convert_from_color(image, palette)
        self.assertEqual(int(labels[0, 0]), 255)
        self.assertEqual(int(labels[0, 1]), 5)

    def test_whu_background_is_ignored_and_foreground_is_contiguous(self):
        source = np.array([[0, 10, 20, 30, 40, 50, 60, 70]], dtype=np.uint8)
        labels = convert_whu_labels(source)
        self.assertEqual(labels.tolist(), [[255, 0, 1, 2, 3, 4, 5, 6]])


if __name__ == "__main__":
    unittest.main()
