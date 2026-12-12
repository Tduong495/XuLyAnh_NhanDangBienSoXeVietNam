"""Tạo ngân hàng mẫu từ ZIP Vietnamese License Plate OCR v1 của wirqhuy."""

import argparse
from collections import Counter
from pathlib import Path
import random
import re
from zipfile import ZipFile

import cv2
import numpy as np

from src.deskew import deskew_plate
from src.recognition import normalize
from src.segmentation import segment_candidates

PREFIX = "lp_ocr_dataset_vi/"


def clean(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def labels(archive: ZipFile, split: str) -> list[tuple[str, str]]:
    text = archive.read(f"{PREFIX}labels/{split}.txt").decode("utf-8-sig")
    return [tuple(row.split("\t", 1)) for row in text.splitlines() if row.strip()]


def samples(archive: ZipFile, cap: int) -> tuple[np.ndarray, np.ndarray, int]:
    # Tách theo cả chuỗi biển vì ảnh cùng biển có thể có trong cả hai thư mục.
    validation = {clean(text) for _, text in labels(archive, "val")}
    training = sorted(labels(archive, "train"))
    random.Random(14).shuffle(training)
    used = set(validation)
    counts = Counter()
    glyphs, chars = [], []
    matched = 0
    for name, label in training:
        text = clean(label)
        if len(text) not in (7, 8, 9) or text in used:
            continue
        if all(counts[c] >= cap for c in text):
            continue
        expected_rows = [len(token) for token in map(clean, label.split()) if token]
        source = cv2.imdecode(np.frombuffer(archive.read(PREFIX+name), np.uint8), cv2.IMREAD_COLOR)
        if source is None:
            continue
        crop, _ = deskew_plate(source)
        for rows in segment_candidates(crop):
            shape = [len(row) for row in rows]
            if shape != [len(text)] and shape != expected_rows:
                continue
            used.add(text)
            matched += 1
            for glyph, char in zip((g for row in rows for g in row), text):
                if counts[char] < cap:
                    glyphs.append(normalize(glyph))
                    chars.append(char)
                    counts[char] += 1
            break
    if not chars:
        raise ValueError("Khong tach duoc ky tu tu tap huan luyen.")
    return np.array(glyphs, dtype=np.uint8), np.array(chars), matched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--output", type=Path, default=Path("models/ocr_glyphs.npz"))
    parser.add_argument("--per-class", type=int, default=24, choices=range(1, 65), metavar="1..64")
    args = parser.parse_args()
    with ZipFile(args.zip) as archive:
        glyphs, chars, matched = samples(archive, args.per_class)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, glyphs=glyphs, labels=chars)
    print(f"{len(glyphs)} mau / {len(set(chars))} ky tu tu {matched} anh: {args.output}")


if __name__ == "__main__":
    main()
