"""Kiểm thử chuẩn hóa biển và luồng nhận dạng trên ảnh giả lập."""

from pathlib import Path
import unittest

import cv2
import numpy as np

from main import read_image
from src.detection import box_iou
from src.pipeline import analyze
from src.recognition import normalize_plate, recognize


class RecognitionTests(unittest.TestCase):
    def test_confusable_symbols_follow_digit_and_letter_positions(self):
        for text, expected in (("3DF-12B45", "30F12845"), ("30012345", "30D12345"),
                               ("308-53D.81", "30B53081"), (" 30f-123.45 ", "30F12345")):
            with self.subTest(text=text):
                self.assertEqual(normalize_plate(text), (expected, True))

    def test_invalid_region_and_short_text_are_flagged(self):
        for text, expected in (("00A12345", "00A12345"), ("abc?!", "ABC"), ("", "")):
            with self.subTest(text=text):
                self.assertEqual(normalize_plate(text), (expected, False))

    def test_blank_crop_produces_no_reading(self):
        blank = np.zeros((48, 150, 3), dtype=np.uint8)
        for method in ("template", "hog"):
            with self.subTest(method=method):
                self.assertEqual(recognize(blank, method), ("", False, 0.0, []))

    def test_full_image_detection_and_recognition(self):
        path = Path(__file__).resolve().parents[1] / "data" / "images" / "anh_gia_lap.png"
        image = read_image(path)
        for method in ("template", "hog"):
            with self.subTest(method=method):
                plates = analyze(image, method)
                self.assertTrue(plates)
                self.assertEqual(plates[0].text, "30F12345")
                self.assertTrue(plates[0].syntax_ok)
                self.assertEqual(plates[0].row_lengths, [8])
                self.assertGreaterEqual(box_iou(plates[0].box.as_list(), [290, 300, 221, 53]), 0.70)

    def test_two_row_reading_concatenates_rows_in_order(self):
        crop = np.full((115, 185, 3), 245, dtype=np.uint8)
        for text, baseline in (("59A1", (40, 47)), ("12345", (29, 95))):
            cv2.putText(crop, text, baseline, cv2.FONT_HERSHEY_SIMPLEX, 1.15,
                        (20, 20, 20), 2, cv2.LINE_AA)
        for method in ("template", "hog"):
            with self.subTest(method=method):
                text, valid, _, lengths = recognize(crop, method)
                self.assertEqual(text, "59A112345")
                self.assertTrue(valid)
                self.assertEqual(lengths, [4, 5])


if __name__ == "__main__":
    unittest.main()
