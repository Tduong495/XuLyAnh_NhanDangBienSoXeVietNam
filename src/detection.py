"""Định vị biển số bằng Sobel, top-hat, closing và contour."""

from dataclasses import dataclass

import cv2
import numpy as np

from src.preprocessing import closing_numpy, sobel_vertical_edges_numpy, top_hat_numpy


@dataclass(frozen=True)
class PlateBox:
    x: int
    y: int
    w: int
    h: int
    score: float

    def as_list(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]


def locate_plates(image: np.ndarray, limit: int = 8) -> list[PlateBox]:
    height, width = image.shape[:2]
    scale = min(1.0, 960 / max(height, width))
    sw, sh = max(1, round(width * scale)), max(1, round(height * scale))
    small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1 else image
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    if int(gray.max()) - int(gray.min()) < 12:
        return []

    normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    contrast = np.maximum(top_hat_numpy(normalized), top_hat_numpy(255 - normalized))
    edges = sobel_vertical_edges_numpy(normalized)
    combined = cv2.addWeighted(edges, 0.75, contrast, 0.25, 0)
    _, binary = cv2.threshold(combined, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    candidates = []
    # Hai kích thước kernel cho cụm chữ nhỏ và biển số lớn/gần.
    for kw, kh in ((13, 3), (25, 7), (41, 9)):
        mask = closing_numpy(binary, kw, kh)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 26 or h < 9 or not 1.05 <= w / h <= 9.0:
                continue
            if not 0.0006 <= (w * h) / (sw * sh) <= 0.26:
                continue
            fill = cv2.contourArea(contour) / (w * h)
            density = float(np.count_nonzero(binary[y:y+h, x:x+w])) / (w*h)
            if fill < 0.22 or not 0.07 <= density <= 0.66:
                continue
            candidates.append(PlateBox(x, y, w, h, fill * min(density, 0.4)))

    # Căn lại hộp bằng đường viền vùng độ sáng khi nó chứa cụm biên ký tự.
    # Điều này giữ biên biển số ngay cả khi Sobel chỉ nối phần giữa các chữ.
    _, bright = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    edge_candidates = tuple(candidates)
    for intensity in (bright, 255-bright):
        contours, _ = cv2.findContours(intensity, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w*h
            if w < 26 or h < 9 or not 1.05 <= w/h <= 9 or area > 0.26*sw*sh:
                continue
            fill = cv2.contourArea(contour) / area
            if fill < 0.65:
                continue
            hits = sum(
                x <= c.x + c.w/2 <= x+w and y <= c.y + c.h/2 <= y+h
                for c in edge_candidates
                if c.w <= 1.20*w and c.h <= 1.20*h
            )
            if hits and 0.07 <= np.count_nonzero(binary[y:y+h, x:x+w])/area <= 0.66:
                candidates.append(PlateBox(x, y, w, h, 0.35 + 0.15*fill))

    boxes = []
    for candidate in sorted(candidates, key=lambda box: box.score, reverse=True):
        x, y, w, h = candidate.as_list()
        if candidate.score > 0.40:
            px, py = max(2, round(w * 0.015)), max(2, round(h * 0.045))
        else:
            px, py = max(3, round(w * 0.07)), max(3, round(h * 0.20))
        left, top = max(0, x-px), max(0, y-py)
        right, bottom = min(sw, x+w+px), min(sh, y+h+py)
        x0, y0 = round(left * width / sw), round(top * height / sh)
        x1, y1 = round(right * width / sw), round(bottom * height / sh)
        box = PlateBox(x0, y0, x1-x0, y1-y0, candidate.score)
        if any(box_iou(box.as_list(), prior.as_list()) > 0.40 for prior in boxes):
            continue
        boxes.append(box)
        if len(boxes) >= limit:
            break
    return boxes


def box_iou(a: list[int], b: list[int]) -> float:
    x, y, w, h = a
    bx, by, bw, bh = b
    intersection = max(0, min(x+w, bx+bw) - max(x, bx)) * max(
        0, min(y+h, by+bh) - max(y, by)
    )
    union = w*h + bw*bh - intersection
    return intersection / union if union else 0.0
