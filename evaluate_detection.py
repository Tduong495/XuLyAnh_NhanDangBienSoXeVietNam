"""Đánh giá bộ định vị trên tập ảnh có nhãn YOLO dạng hộp, một biển mỗi ảnh."""

import argparse
import csv
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from main import read_image
from src.detection import box_iou, locate_plates


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_box(label: Path, width: int, height: int) -> list[int]:
    fields = label.read_text(encoding="utf-8-sig").split()
    if len(fields) != 5:
        raise ValueError(f"Can dung mot nhan YOLO: {label}")
    _, cx, cy, w, h = fields
    cx, cy, w, h = map(float, (cx, cy, w, h))
    left, right = round((cx-w/2)*width), round((cx+w/2)*width)
    top, bottom = round((cy-h/2)*height), round((cy+h/2)*height)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"Hop nhan khong hop le: {label}")
    return [left, top, right-left, bottom-top]


def evaluate(folder: Path) -> list[dict]:
    rows = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        image = read_image(path)
        h, w = image.shape[:2]
        expected = read_box(path.with_suffix(".txt"), w, h)
        start = perf_counter()
        boxes = locate_plates(image)
        elapsed = (perf_counter()-start)*1000
        overlaps = [box_iou(box.as_list(), expected) for box in boxes]
        rows.append({"image": path.name, "box_height": expected[3], "proposals": len(boxes),
                     "top_iou": overlaps[0] if overlaps else 0.0,
                     "best_iou": max(overlaps, default=0.0), "elapsed_ms": round(elapsed, 3)})
    if not rows:
        raise ValueError(f"Khong tim thay anh trong {folder}.")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/public_detection.csv"))
    args = parser.parse_args()
    rows = evaluate(args.folder)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for field in ("top_iou", "best_iou"):
        hits = sum(row[field] >= 0.5 for row in rows)
        avg = mean(row[field] for row in rows)
        print(f"{field}: IoU >= 0.5 tren {hits}/{len(rows)} anh, IoU trung binh {avg:.4f}")
    small = [row for row in rows if row["box_height"] < 30]
    if small:
        hits = sum(row["top_iou"] >= 0.5 for row in small)
        print(f"Bien cao duoi 30 px: khung dung dau dat nguong tren {hits}/{len(small)} anh")
    print(f"Thoi gian dinh vi trung vi: {median(row['elapsed_ms'] for row in rows):.1f} ms")
    print(f"CSV: {args.output}")


if __name__ == "__main__":
    main()
