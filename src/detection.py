"""Định vị biển số bằng Sobel, top-hat, closing và contour."""

from dataclasses import dataclass

import cv2
import numpy as np

from src.preprocessing import closing_numpy, sobel_vertical_edges_numpy, top_hat_numpy


CLOSING_KERNELS = ((7, 3), (13, 5), (21, 9), (33, 9), (17, 17), (41, 13))
BRIGHTNESS_OFFSETS = (-45, -20, 0, 24, 50, 75)


@dataclass(frozen=True)
class PlateBox:
    x: int
    y: int
    w: int
    h: int
    score: float

    def as_list(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]


def edge_map(gray: np.ndarray) -> np.ndarray:
    contrast = np.maximum(top_hat_numpy(gray), top_hat_numpy(255 - gray))
    edges = sobel_vertical_edges_numpy(gray)
    combined = cv2.addWeighted(edges, 0.75, contrast, 0.25, 0)
    _, binary = cv2.threshold(combined, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return binary


def plate_shape(box: tuple[int, int, int, int], width: int, height: int) -> bool:
    _, _, w, h = box
    return w >= 17 and h >= 7 and 0.74 <= w / h <= 8.5 and w * h <= 0.36 * width * height


def extend_box(
    box: tuple[int, int, int, int], px: int, py: int, width: int, height: int
) -> tuple[int, int, int, int]:
    x, y, w, h = box
    left, top = max(0, x - px), max(0, y - py)
    right, bottom = min(width, x + w + px), min(height, y + h + py)
    return left, top, right - left, bottom - top


def propose(gray: np.ndarray, binary: np.ndarray) -> list[PlateBox]:
    height, width = gray.shape
    integral = cv2.integral(binary // 255)
    candidates: dict[tuple[int, int, int, int], float] = {}

    def add(rect: tuple[int, int, int, int], score: float, px: int, py: int) -> None:
        rect = extend_box(rect, px, py, width, height)
        candidates[rect] = max(candidates.get(rect, 0.0), score)

    # Kernel ngang nhỏ cho biển xa, kernel cao hơn nối hai hàng ký tự.
    for kw, kh in CLOSING_KERNELS:
        mask = closing_numpy(binary, kw, kh)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            rect = cv2.boundingRect(contour)
            if not plate_shape(rect, width, height):
                continue
            _, _, w, h = rect
            fill = cv2.contourArea(contour) / (w * h)
            density = region_density(integral, rect)
            if fill >= 0.20 and 0.064 <= density <= 0.67:
                score = 0.09 + 0.12 * fill + 0.16 * min(density, 0.4)
                add(rect, score, max(2, round(w * 0.06)), max(2, round(h * 0.24)))

    # Căn lại biên trên nhiều mức sáng, vì mặt biển có thể hòa với thân xe.
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    levels = sorted({int(np.clip(otsu + delta, 20, 240)) for delta in BRIGHTNESS_OFFSETS})
    for level in levels:
        _, bright = cv2.threshold(gray, level, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(bright, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            rect = cv2.boundingRect(contour)
            if not plate_shape(rect, width, height):
                continue
            _, _, w, h = rect
            area = w * h
            fill = cv2.contourArea(contour) / area
            density = region_density(integral, rect)
            if fill >= 0.61 and 0.048 <= density <= 0.67:
                score = 0.16 + 0.16 * fill + 0.20 * min(density, 0.33)
                add(rect, score, max(1, round(w * 0.012)), max(1, round(h * 0.025)))

    boxes = (PlateBox(*rect, score) for rect, score in candidates.items())
    return sorted(boxes, key=lambda box: box.score, reverse=True)


def region_density(integral: np.ndarray, rect: tuple[int, int, int, int]) -> float:
    x, y, w, h = rect
    total = integral[y + h, x + w] - integral[y, x + w] - integral[y + h, x] + integral[y, x]
    return float(total) / (w * h)


def row_evidence(glyphs: np.ndarray, crop_width: int, target: float) -> float:
    if len(glyphs) < 2:
        return 0.0
    # Giữ cụm nét có chiều cao và tâm cùng dòng với một nét tham chiếu.
    heights = glyphs[:, 3]
    centers = glyphs[:, 1] + heights * 0.5
    best = 0.0
    for center, height in zip(centers, heights):
        aligned_y = np.abs(centers - center) < height * 0.36
        similar_height = (heights >= height * 0.65) & (heights <= height * 1.44)
        row = glyphs[aligned_y & similar_height]
        if len(row) < 2:
            continue
        covered = ((row[:, 0] + row[:, 2]).max() - row[:, 0].min()) / crop_width
        balance = 1 - min(1, abs(len(row) - target) / target)
        score = balance * min(1.0, covered / 0.60)
        best = max(best, float(score))
    return best


def text_evidence(patch: np.ndarray) -> float:
    height, width = patch.shape
    scale = min(56 / height, 180 / width)
    sw, sh = max(3, round(width * scale)), max(3, round(height * scale))
    patch = cv2.resize(patch, (sw, sh), interpolation=cv2.INTER_LINEAR)
    _, bright = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    best = 0.0
    for mask in (bright, 255 - bright):
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        x, y, w, h, area = stats[1:].T
        size_ok = (h >= 0.19 * sh) & (h <= 0.86 * sh) & (w >= 2) & (w <= 0.89 * h)
        enough_ink = (area >= 7) & (area >= w * h * 0.19)
        interior = (x > 0) & (x + w < sw) & (y > 0) & (y + h < sh)
        glyphs = stats[1:][size_ok & enough_ink & interior]
        if not len(glyphs):
            continue
        evidence = 0.0
        if width / height >= 1.8:
            evidence = row_evidence(glyphs[glyphs[:, 3] >= 0.31 * sh], sw, 7.0)
        if width / height <= 3.0:
            center = glyphs[:, 1] + glyphs[:, 3] * 0.5
            upper = row_evidence(glyphs[center < sh * 0.50], sw, 3.5)
            lower = row_evidence(glyphs[center >= sh * 0.50], sw, 4.5)
            evidence = max(evidence, (upper * lower) ** 0.5)
        best = max(best, evidence)
    return best


def overlap(a: PlateBox, b: PlateBox) -> float:
    return box_iou(a.as_list(), b.as_list())


def locate_plates(image: np.ndarray, limit: int = 8) -> list[PlateBox]:
    if limit <= 0:
        return []
    height, width = image.shape[:2]
    scale = min(1.0, 1060 / max(height, width))
    sw, sh = max(1, round(width * scale)), max(1, round(height * scale))
    small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1 else image
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    if int(gray.max()) - int(gray.min()) < 12:
        return []
    normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    candidates = propose(normalized, edge_map(normalized))
    shortlist = []
    for box in candidates:
        if any(overlap(box, seen) > 0.82 for seen in shortlist):
            continue
        shortlist.append(box)
        if len(shortlist) >= 90:
            break

    ranked = []
    for box in shortlist:
        x, y, w, h = box.as_list()
        evidence = text_evidence(gray[y:y + h, x:x + w])
        score = 0.42 * box.score + 0.53 * evidence
        if score > 0.05:
            ranked.append(PlateBox(x, y, w, h, score))

    outputs = []
    for box in sorted(ranked, key=lambda item: item.score, reverse=True):
        left, top = round(box.x * width / sw), round(box.y * height / sh)
        right = round((box.x + box.w) * width / sw)
        bottom = round((box.y + box.h) * height / sh)
        result_box = PlateBox(left, top, right - left, bottom - top, box.score)
        if all(overlap(result_box, other) <= 0.55 for other in outputs):
            outputs.append(result_box)
        if len(outputs) >= limit:
            break
    return outputs


def box_iou(a: list[int], b: list[int]) -> float:
    x, y, w, h = a
    bx, by, bw, bh = b
    intersection = max(0, min(x+w, bx+bw) - max(x, bx)) * max(
        0, min(y+h, by+bh) - max(y, by)
    )
    union = w*h + bw*bh - intersection
    return intersection / union if union else 0.0
