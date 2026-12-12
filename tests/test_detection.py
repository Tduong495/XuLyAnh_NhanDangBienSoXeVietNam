"""Kiểm thử định vị và hiệu chỉnh bằng ảnh giả lập tái tạo được."""

from pathlib import Path
import unittest

import cv2
import numpy as np

from main import read_image
from src.deskew import deskew_plate
from src.detection import box_iou, locate_plates


class DetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sample = Path(__file__).resolve().parents[1] / "data" / "images" / "anh_gia_lap.png"
        cls.image = read_image(sample)

    def test_one_row_plate_in_normal_and_low_light(self):
        expected = [290, 300, 221, 53]
        for brightness in (1.0, 0.6):
            with self.subTest(brightness=brightness):
                image = cv2.convertScaleAbs(self.image, alpha=brightness)
                boxes = locate_plates(image, limit=1)
                self.assertEqual(len(boxes), 1)
                self.assertGreaterEqual(box_iou(boxes[0].as_list(), expected), 0.70)

    def test_small_plate_below_grille_at_original_resolution(self):
        scene = np.full((720, 1280, 3), 90, dtype=np.uint8)
        for x in range(450, 760, 12):
            cv2.rectangle(scene, (x, 275), (x + 5, 350), (155, 155, 155), -1)
        plate = cv2.resize(self.image[300:353, 290:511], (78, 19), interpolation=cv2.INTER_AREA)
        scene[381:400, 616:694] = plate
        boxes = locate_plates(scene, limit=1)
        self.assertEqual(len(boxes), 1)
        self.assertGreaterEqual(box_iou(boxes[0].as_list(), [616, 381, 78, 19]), 0.50)

    def test_two_row_plate_and_deskew(self):
        plate = np.full((115, 185, 3), 245, dtype=np.uint8)
        cv2.rectangle(plate, (2, 2), (182, 112), (40, 40, 40), 2)
        for text, position in (("59A1", (40, 47)), ("12345", (29, 95))):
            cv2.putText(plate, text, position, cv2.FONT_HERSHEY_SIMPLEX, 1.15,
                        (20, 20, 20), 2, cv2.LINE_AA)

        scene = np.full((340, 540, 3), 70, dtype=np.uint8)
        scene[100:215, 200:385] = plate
        rotation = cv2.getRotationMatrix2D((292, 158), 9, 1)
        rotated = cv2.warpAffine(scene, rotation, (540, 340), borderValue=(70, 70, 70))
        corners = np.array([[[200, 100], [384, 100], [384, 214], [200, 214]]], dtype=np.float32)
        expected = list(cv2.boundingRect(cv2.transform(corners, rotation)))

        boxes = locate_plates(rotated, limit=1)
        self.assertEqual(len(boxes), 1)
        x, y, w, h = boxes[0].as_list()
        self.assertGreaterEqual(box_iou([x, y, w, h], expected), 0.65)
        corrected, angle = deskew_plate(rotated[y:y + h, x:x + w])
        self.assertEqual(corrected.shape, (h, w, 3))
        self.assertAlmostEqual(angle, -9, delta=1.5)

    def test_blank_image_returns_no_candidates(self):
        self.assertEqual(locate_plates(np.zeros_like(self.image)), [])


if __name__ == "__main__":
    unittest.main()
