"""So khớp mẫu, HOG + k-NN và bộ đối chiếu Tesseract tùy chọn."""

from functools import lru_cache
import os
from pathlib import Path
import re
import shutil
import string
import subprocess

import cv2
import numpy as np

from src.segmentation import geometry_score, segment_candidates

ALPHABET = string.digits + string.ascii_uppercase
METHODS = ("template", "hog", "tesseract")
SERIES = "ABCDEFGHKLMNPSTUVXYZ"
PROVINCE_CODES = frozenset(
    "11 12 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 "
    "37 38 39 40 41 43 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 "
    "66 67 68 69 70 71 72 73 74 75 76 77 78 79 81 82 83 84 85 86 88 89 90 92 93 "
    "94 95 97 98 99".split()
)
FONT_FACES = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
              cv2.FONT_HERSHEY_COMPLEX_SMALL, cv2.FONT_HERSHEY_TRIPLEX)
PUBLIC_GLYPHS = Path(__file__).resolve().parents[1] / "models" / "ocr_glyphs.npz"
HOG = cv2.HOGDescriptor((24, 32), (8, 8), (4, 4), (4, 4), 9)


def normalize(glyph: np.ndarray) -> np.ndarray:
    x, y, w, h = cv2.boundingRect(glyph)
    canvas = np.zeros((32, 24), np.uint8)
    if w and h:
        scale = min(20/w, 28/h)
        sw, sh = max(1, round(w*scale)), max(1, round(h*scale))
        crop = cv2.resize(glyph[y:y+h, x:x+w], (sw, sh), interpolation=cv2.INTER_AREA)
        left, top = (24-sw)//2, (32-sh)//2
        canvas[top:top+sh, left:left+sw] = crop
    return canvas


@lru_cache(maxsize=1)
def prototypes() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    labels, vectors, features = [], [], []
    for char in ALPHABET:
        for font in FONT_FACES:
            for thickness in (1, 2, 3):
                glyph = np.zeros((64, 64), np.uint8)
                cv2.putText(glyph, char, (8, 46), font, 1.25, 255, thickness, cv2.LINE_AA)
                glyph = normalize(glyph)
                labels.append(char)
                vectors.append(glyph.flatten())
                features.append(HOG.compute(glyph).flatten())
    if PUBLIC_GLYPHS.is_file():
        with np.load(PUBLIC_GLYPHS, allow_pickle=False) as bank:
            for label, glyph in zip(bank["labels"], bank["glyphs"], strict=True):
                labels.append(str(label))
                vectors.append(glyph.flatten())
                features.append(HOG.compute(glyph).flatten())
    source = os.environ.get("ALPR_GLYPHS", "").strip()
    if source:
        directory = Path(source)
        if not directory.is_dir():
            raise RuntimeError(f"Thu muc ALPR_GLYPHS khong ton tai: {directory}")
        for label in ALPHABET:
            for file in sorted((directory / label).glob("*.png")):
                image = cv2.imdecode(np.frombuffer(file.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise RuntimeError(f"Khong doc duoc mau ky tu: {file}")
                glyph = normalize(image)
                if not glyph.any():
                    raise RuntimeError(f"Mau ky tu rong: {file}")
                labels.append(label)
                vectors.append(glyph.flatten())
                features.append(HOG.compute(glyph).flatten())
    templates = np.array(vectors, np.float32) / 255.0
    templates /= np.maximum(np.linalg.norm(templates, axis=1, keepdims=True), 1e-6)
    feature_matrix = np.array(features)
    squared_norms = np.einsum("ij,ij->i", feature_matrix, feature_matrix)
    return np.array(labels), templates, feature_matrix, squared_norms


def classify(glyph: np.ndarray, method: str) -> tuple[str, float]:
    labels, templates, features, squared_norms = prototypes()
    glyph = normalize(glyph)
    if method == "template":
        vector = glyph.flatten().astype(np.float32) / 255
        vector /= max(np.linalg.norm(vector), 1e-6)
        scores = np.einsum("ij,j->i", templates, vector)
        idx = int(np.argmax(scores))
        return str(labels[idx]), float(scores[idx])

    query = HOG.compute(glyph).flatten()
    squares = squared_norms + np.dot(query, query) - 2*np.einsum("ij,j->i", features, query)
    distances = np.sqrt(np.maximum(squares, 0))
    neighbors = np.argsort(distances, kind="stable")[:3]
    votes = {}
    for idx in neighbors:
        label = str(labels[idx])
        votes[label] = votes.get(label, 0.0) + 1.0/(0.1 + float(distances[idx]))
    label = max(votes, key=votes.get)
    nearest = min(float(distances[idx]) for idx in neighbors if labels[idx] == label)
    return label, 1.0/(1.0+nearest)


def normalize_plate(text: str) -> tuple[str, bool]:
    raw = re.sub(r"[^A-Z0-9]", "", text.upper())
    # Các dạng dân sự thông dụng: 2 số, 1–2 ký tự seri, 4–5 chữ số.
    to_digit = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "B": "8", "S": "5"})
    to_letter = str.maketrans({"0": "D", "8": "B", "5": "S"})
    choices = []
    for suffix in (5, 4):
        series = raw[2:-suffix]
        if len(series) not in (1, 2):
            continue
        middle = series[0].translate(to_letter) + series[1:]
        fixed = raw[:2].translate(to_digit) + middle + raw[-suffix:].translate(to_digit)
        valid_series = middle[0] in SERIES and (len(middle) == 1 or middle[1] in SERIES + string.digits)
        if fixed[:2] in PROVINCE_CODES and valid_series and fixed[-suffix:].isdigit():
            changes = sum(a != b for a, b in zip(raw, fixed))
            choices.append((changes, fixed))
    return (min(choices)[1], True) if choices else (raw, False)


def recognize(crop: np.ndarray, method: str) -> tuple[str, bool, float, list[int]]:
    if method == "tesseract":
        binary = shutil.which("tesseract")
        if binary is None:
            raise RuntimeError("Chua cai Tesseract hoac chua them vao PATH.")
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        _, png = cv2.imencode(".png", gray)
        result = subprocess.run(
            [binary, "stdin", "stdout", "--psm", "6", "-c",
             "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"],
            input=png.tobytes(), capture_output=True, timeout=12, check=False,
        )
        if result.returncode:
            raise RuntimeError("Tesseract khong the doc anh bien so.")
        text, valid = normalize_plate(result.stdout.decode("utf-8", errors="replace"))
        return text, valid, 0.0, []

    best = None
    for rows in segment_candidates(crop)[:5]:
        predictions = [classify(glyph, method) for row in rows for glyph in row]
        text, valid = normalize_plate("".join(char for char, _ in predictions))
        confidence = float(np.mean([score for _, score in predictions]))
        rank = confidence + 0.12 * valid + 0.10 * geometry_score(rows)
        if best is None or rank > best[0]:
            best = (rank, text, valid, confidence, [len(row) for row in rows])
    return best[1:] if best else ("", False, 0.0, [])
