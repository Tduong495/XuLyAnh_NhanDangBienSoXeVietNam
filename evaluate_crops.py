"""So sánh các phương pháp OCR trên ảnh biển cắt sẵn trong tập công khai."""

import argparse
import csv
from pathlib import Path
import random
from zipfile import ZipFile

import cv2
import numpy as np

from evaluate import edit_distance
from prepare_glyphs import PREFIX, clean, labels
from src.deskew import deskew_plate
from src.recognition import METHODS, recognize


LAYOUTS = ("mot-dong", "hai-dong", "khong-ro")


def read_layouts(path: Path) -> dict[str, str]:
    layouts = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"image", "layout"}.issubset(reader.fieldnames):
            raise ValueError("CSV can cot image va layout.")
        for row in reader:
            image = (row["image"] or "").strip()
            layout = (row["layout"] or "").strip()
            if not image or layout not in LAYOUTS or image in layouts:
                raise ValueError(f"Nhan bo cuc khong hop le o dong {reader.line_num}.")
            layouts[image] = layout
    return layouts


def evaluate(archive: ZipFile, count: int, methods: list[str], seed: int,
             layouts: dict[str, str] | None = None) -> list[dict]:
    distinct = {}
    for relative, label in sorted(labels(archive, "val")):
        expected = clean(label)
        if expected:
            distinct.setdefault(expected, relative)
    if not 1 <= count <= len(distinct):
        raise ValueError(f"So anh can nam trong khoang 1..{len(distinct)}.")

    records = []
    for expected, relative in random.Random(seed).sample(sorted(distinct.items()), count):
        image = cv2.imdecode(np.frombuffer(archive.read(PREFIX+relative), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Khong doc duoc anh: {relative}")
        crop, _ = deskew_plate(image)
        for method in methods:
            text, valid, _, _ = recognize(crop, method)
            row = {"image": relative, "method": method, "exact": text == expected,
                   "characters": len(expected), "edit_errors": edit_distance(expected, text),
                   "empty": not text, "syntax_ok": valid}
            if layouts is not None:
                row["layout"] = layouts.get(relative, "khong-ro")
            records.append(row)
    return records


def summary(group: list[dict]) -> str:
    exact = sum(row["exact"] for row in group)
    cer = sum(row["edit_errors"] for row in group) / sum(row["characters"] for row in group)
    return f"dung ca bien {exact}/{len(group)}, CER {cer:.2%}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["template", "hog"])
    parser.add_argument("--output", type=Path, default=Path("results/public_crop_ocr.csv"))
    parser.add_argument("--layout-labels", type=Path, help="CSV image,layout doc tu quan sat anh")
    args = parser.parse_args()
    methods = list(dict.fromkeys(args.methods))
    layouts = read_layouts(args.layout_labels) if args.layout_labels else None
    with ZipFile(args.zip) as archive:
        rows = evaluate(archive, args.count, methods, args.seed, layouts)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for method in methods:
        group = [row for row in rows if row["method"] == method]
        print(f"{method}: {summary(group)}")
        if layouts is not None:
            for layout in LAYOUTS:
                subgroup = [row for row in group if row["layout"] == layout]
                if subgroup:
                    print(f"  {layout}: {summary(subgroup)}")
    print(f"CSV: {args.output}")


if __name__ == "__main__":
    main()
