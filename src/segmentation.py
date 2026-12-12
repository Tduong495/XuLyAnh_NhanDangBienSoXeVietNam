"""Ngưỡng Otsu và histogram chiếu để tách dòng và ký tự."""

import cv2
import numpy as np


def runs(projection: np.ndarray, minimum: int) -> list[tuple[int, int]]:
    active = np.concatenate(([False], projection >= minimum, [False]))
    edges = np.flatnonzero(active[1:] != active[:-1])
    return [(int(start), int(end)) for start, end in zip(edges[::2], edges[1::2])]


def segment(image: np.ndarray) -> list[list[np.ndarray]]:
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    alternatives = []
    for mask in (dark, 255 - dark):
        # Loại đường viền và vùng lớn dính mép trước khi chiếu histogram.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        cleaned = np.zeros_like(mask)
        keep = np.zeros(count, dtype=bool)
        for label, (x, y, cw, ch, area) in enumerate(stats[1:], start=1):
            if x == 0 or y == 0 or x+cw == w or y+ch == h:
                continue
            if ch < max(5, h * 0.16) or ch > 0.91*h or cw > 0.25*w or area < 5:
                continue
            keep[label] = True
        cleaned[keep[labels]] = 255

        rows = []
        for top, bottom in runs(np.count_nonzero(cleaned, axis=1), max(2, w // 40)):
            if bottom-top < max(5, h * 0.17):
                continue
            band = cleaned[top:bottom]
            columns = np.count_nonzero(band, axis=0)
            spans = runs(columns, 1)
            widths = [right-left for left, right in spans if right-left >= 3]
            typical = float(np.median(widths)) if widths else 0
            split_spans = []
            for left, right in spans:
                width = right-left
                if typical >= 4 and width >= 1.65*typical:
                    middle = left + width//2
                    margin = max(1, width//5)
                    split = middle - margin + int(np.argmin(columns[middle-margin:middle+margin+1]))
                    if columns[split] <= (bottom-top)*0.24:
                        split_spans.extend(((left, split), (split, right)))
                        continue
                split_spans.append((left, right))
            glyphs = []
            for left, right in split_spans:
                if right-left < 2:
                    continue
                glyph = band[:, left:right]
                if np.count_nonzero(np.any(glyph, axis=1)) >= 0.5*(bottom-top):
                    glyphs.append(glyph)
            if len(glyphs) >= 2:
                rows.append(glyphs)

        size = sum(map(len, rows))
        if 1 <= len(rows) <= 2 and size <= 12:
            alternatives.append((min(size, 9) - max(0, size-9), rows))
    return max(alternatives, key=lambda option: option[0])[1] if alternatives else []
