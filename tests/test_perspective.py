import unittest

import cv2
import numpy as np

from alpr.perspective import rectify, shape_candidate


class PerspectiveTests(unittest.TestCase):
    def test_unordered_corners_rectify_to_a_horizontal_plate(self):
        corners = np.float32([[21, 43], [129, 22], [132, 49], [24, 73]])
        shuffled = corners[[2, 1, 0, 3]]
        area = cv2.contourArea(corners)
        candidate = shape_candidate(shuffled, 'edges', area, 1., (120, 160, 3))
        self.assertIsNotNone(candidate)
        image = np.zeros((120, 160, 3), dtype=np.uint8)
        colors = ((220, 0, 0), (0, 220, 0), (0, 0, 220), (220, 220, 220))
        for corner, color in zip(corners, colors):
            cv2.circle(image, tuple(corner.astype(int)), 3, color, -1)
        corrected = rectify(image, candidate)
        self.assertGreater(corrected.shape[1] / corrected.shape[0], 2.45)
        pixels = [corrected[0, 0], corrected[0, -1], corrected[-1, -1], corrected[-1, 0]]
        np.testing.assert_array_equal(pixels, colors)

    def test_level_rectangle_does_not_use_the_tilt_fallback(self):
        corners = np.float32([[14, 15], [101, 15], [101, 40], [14, 40]])
        self.assertIsNone(shape_candidate(corners, 'brightness', cv2.contourArea(corners), 1., (90, 120, 3)))


if __name__ == '__main__':
    unittest.main()
