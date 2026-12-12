"""Ước lượng độ nghiêng từ đường gần ngang và hiệu chỉnh ảnh đã cắt."""

import math

import cv2
import numpy as np


def deskew_plate(image: np.ndarray) -> tuple[np.ndarray, float]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, max(12, w // 6),
                            minLineLength=max(12, w // 3), maxLineGap=w // 12)
    angles = []
    if lines is not None:
        for x0, y0, x1, y1 in lines.reshape(-1, 4):
            angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
            angle = (angle + 90) % 180 - 90
            if abs(angle) <= 25:
                angles.append(angle)
    angle = float(np.median(angles)) if angles else 0.0
    if abs(angle) < 0.8:
        return image, 0.0
    matrix = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE), angle
