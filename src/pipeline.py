"""Luồng chung cho CLI, ảnh, video và thực nghiệm."""

from dataclasses import dataclass

import cv2
import numpy as np

from src.deskew import deskew_plate
from src.detection import PlateBox, box_iou, locate_plates
from src.recognition import METHODS, recognize


@dataclass
class PlateResult:
    box: PlateBox
    crop: np.ndarray
    text: str
    syntax_ok: bool
    angle: float
    row_lengths: list[int]
    score: float

    def as_dict(self) -> dict:
        return {"bbox": self.box.as_list(), "plate_text": self.text,
                "syntax_ok": self.syntax_ok, "angle_degrees": round(self.angle, 2),
                "row_lengths": self.row_lengths}


def analyze(image: np.ndarray, method: str = "hog") -> list[PlateResult]:
    if method not in METHODS:
        raise ValueError("Phuong phap OCR khong hop le.")
    proposals = []
    for box in locate_plates(image, limit=3 if method == "tesseract" else 8):
        x, y, w, h = box.as_list()
        crop, angle = deskew_plate(image[y:y+h, x:x+w])
        text, valid, confidence, rows = recognize(crop, method)
        proposals.append(PlateResult(box, crop, text, valid, angle, rows, box.score + confidence*0.25))
    proposals.sort(key=lambda plate: (plate.syntax_ok, plate.score), reverse=True)
    if not proposals or not proposals[0].syntax_ok:
        return proposals[:1]

    plates = []
    for plate in proposals:
        if not plate.syntax_ok:
            continue
        if any(box_iou(plate.box.as_list(), earlier.box.as_list()) > 0.25 for earlier in plates):
            continue
        plates.append(plate)
    return plates


def annotate(image: np.ndarray, plates: list[PlateResult]) -> np.ndarray:
    annotated = image.copy()
    for plate in plates:
        x, y, w, h = plate.box.as_list()
        color = (60, 210, 15) if plate.syntax_ok else (0, 170, 255)
        cv2.rectangle(annotated, (x, y), (x+w-1, y+h-1), color, 2)
        if plate.text:
            cv2.putText(annotated, plate.text, (x, max(16, y-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return annotated
