"""Tách dòng và ký tự từ histogram trên nhiều cách nhị phân hóa."""

import cv2
import numpy as np


def runs(projection: np.ndarray, minimum: int) -> list[tuple[int, int]]:
    active = np.concatenate(([False], projection >= minimum, [False]))
    edges = np.flatnonzero(active[1:] != active[:-1])
    return [(int(start), int(end)) for start, end in zip(edges[::2], edges[1::2])]


def clean_mask(mask: np.ndarray, two_rows: bool) -> np.ndarray:
    h, w = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    min_height = h * (0.18 if two_rows else 0.29)
    max_height = h * 0.64 if two_rows else h
    for label, (x, y, cw, ch, area) in enumerate(stats[1:], start=1):
        # Nét bị cắt sát mép vẫn có ích; loại nền và đường viền theo hình dạng.
        frame_like = cw >= 0.68*w or (ch >= 0.90*h and cw >= 0.24*w)
        if not frame_like and min_height <= ch <= max_height and area >= 10 and cw >= 2:
            keep[label] = True
    return keep[labels].astype(np.uint8) * 255


def row_candidates(mask: np.ndarray, two_rows: bool) -> list[tuple[int, int]]:
    h, w = mask.shape
    counts = np.count_nonzero(mask, axis=1)
    spans = [(a, b) for a, b in runs(counts, max(2, w//55)) if b-a >= h*0.15]
    if not np.any(counts):
        return []
    if not two_rows:
        return [(int(np.flatnonzero(counts)[0]), int(np.flatnonzero(counts)[-1])+1)]
    if len(spans) == 2:
        return spans
    middle_start, middle_end = round(h*0.32), round(h*0.68)
    mids = np.arange(middle_start, middle_end)
    cut = int(mids[np.argmin(counts[mids] + abs(mids-h/2)*0.15)])
    return [(0, cut), (cut, h)]


def split_row(band: np.ndarray) -> list[np.ndarray]:
    h, w = band.shape
    if h == 0:
        return []
    projection = np.count_nonzero(band, axis=0)
    spans = runs(projection, max(1, round(h*0.04)))
    widths = [b-a for a, b in spans if 0.17*h <= b-a <= 0.93*h]
    typical = float(np.median(widths)) if widths else 0.46*h
    glyphs = []
    for left, right in spans:
        width = right-left
        cuts = [left, right]
        if width >= max(1.65*typical, 0.85*h):
            parts = min(4, max(2, round(width/typical)))
            margin = max(1, width//(parts*5))
            cuts = [left]
            for index in range(1, parts):
                mid = left + round(index*width/parts)
                start = max(cuts[-1]+2, mid-margin)
                stop = min(right-1, mid+margin+1)
                if start < stop:
                    split = start+int(np.argmin(projection[start:stop]))
                    if projection[split] <= h*0.37:
                        cuts.append(split)
            cuts.append(right)
        for a, b in zip(cuts, cuts[1:]):
            glyph = band[:, a:b]
            _, _, gw, gh = cv2.boundingRect(glyph)
            if b-a >= 2 and gh >= h*0.46 and gw <= 1.05*gh:
                glyphs.append(glyph)
    return glyphs


def geometry_score(rows: list[list[np.ndarray]]) -> float:
    count = sum(map(len, rows))
    if len(rows) == 2:
        penalty = min(abs(len(rows[0])-3), abs(len(rows[0])-4))
        penalty += min(abs(len(rows[1])-4), abs(len(rows[1])-5))
    else:
        penalty = min(abs(count-target) for target in (7, 8, 9))
    return -float(penalty) + min(count, 9)*0.015


def segment_candidates(image: np.ndarray) -> list[list[list[np.ndarray]]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if min(h, w) < 3 or int(gray.max()) - int(gray.min()) < 8:
        return []
    scale = min(112/h, 720/w)
    width, height = max(3, round(w*scale)), max(3, round(h*scale))
    gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    block = max(3, round(height*0.28) | 1)
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, block, 7)
    adaptive_dark = cv2.adaptiveThreshold(255-gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, block, 7)
    layouts = (True, False) if w/h <= 2.1 else (False, True)
    candidates = []
    for mask in (255-otsu, otsu, 255-adaptive, 255-adaptive_dark):
        for two_rows in layouts:
            cleaned = clean_mask(mask, two_rows)
            bands = row_candidates(cleaned, two_rows)
            if len(bands) != 1 + two_rows:
                continue
            rows = [split_row(cleaned[top:bottom]) for top, bottom in bands]
            if all(len(row) >= 2 for row in rows) and sum(map(len, rows)) <= 12:
                candidates.append((geometry_score(rows), two_rows == layouts[0], rows))
    candidates.sort(key=lambda item: item[:2], reverse=True)
    return [rows for _, _, rows in candidates]


def segment(image: np.ndarray) -> list[list[np.ndarray]]:
    candidates = segment_candidates(image)
    return candidates[0] if candidates else []
