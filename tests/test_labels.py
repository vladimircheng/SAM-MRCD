import unittest

import numpy as np

from engine.evaluator import _convert_from_color


class LabelSemanticsTest(unittest.TestCase):
    def test_black_is_255_and_clutter_remains_five(self):
        palette = {(0, 0, 0): 6, (255, 0, 0): 5}
        image = np.array([[[0, 0, 0], [255, 0, 0]]], dtype=np.uint8)
        labels = _convert_from_color(image, palette)
        self.assertEqual(int(labels[0, 0]), 255)
        self.assertEqual(int(labels[0, 1]), 5)


if __name__ == "__main__":
    unittest.main()
