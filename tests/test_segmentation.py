"""Kiểm thử tách dòng và ký tự trên các ảnh giả lập có số ký tự biết trước."""

from pathlib import Path
import unittest

import cv2
import numpy as np

from main import read_image
from src.segmentation import runs, segment, segment_candidates


class SegmentationTests(unittest.TestCase):
    def test_projection_preserves_runs_at_both_image_edges(self):
        projection = np.array([3, 5, 0, 1, 4, 0, 2, 4])
        self.assertEqual(runs(projection, minimum=2), [(0, 2), (4, 5), (6, 8)])
        self.assertEqual(runs(np.zeros(3, dtype=int), minimum=2), [])

    def test_one_row_drops_dash_and_decimal_separator(self):
        sample = Path(__file__).resolve().parents[1] / "data" / "images" / "anh_gia_lap.png"
        crop = read_image(sample)[300:353, 290:511]
        rows = segment(crop)
        self.assertEqual([len(row) for row in rows], [8])
        for glyph in rows[0]:
            self.assertEqual(glyph.dtype, np.uint8)
            self.assertGreater(np.count_nonzero(glyph), 0)

    def test_two_rows_with_light_dark_and_close_crop(self):
        plate = np.full((115, 185, 3), 245, dtype=np.uint8)
        cv2.rectangle(plate, (2, 2), (182, 112), (40, 40, 40), 2)
        for text, baseline in (("59A1", (40, 47)), ("12345", (29, 95))):
            cv2.putText(plate, text, baseline, cv2.FONT_HERSHEY_SIMPLEX, 1.15,
                        (20, 20, 20), 2, cv2.LINE_AA)
        samples = {"light": plate, "dark": 255 - plate, "close": plate[20:99, 22:162]}
        for name, crop in samples.items():
            with self.subTest(name=name):
                self.assertEqual([len(row) for row in segment(crop)], [4, 5])

    def test_blank_and_tiny_crops_have_no_candidates(self):
        for shape in ((48, 150, 3), (2, 10, 3)):
            with self.subTest(shape=shape):
                crop = np.full(shape, 127, dtype=np.uint8)
                self.assertEqual(segment_candidates(crop), [])


if __name__ == "__main__":
    unittest.main()
