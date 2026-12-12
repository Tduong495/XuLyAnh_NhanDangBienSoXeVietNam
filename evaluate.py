"""Đánh giá theo JSONL, mỗi dòng là một ảnh với một biển số có nhãn."""

import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

from main import read_image
from src.detection import box_iou, locate_plates
from src.pipeline import analyze
from src.recognition import METHODS


def edit_distance(expected: str, actual: str) -> int:
    previous = list(range(len(actual)+1))
    for i, target in enumerate(expected, 1):
        row = [i]
        for j, char in enumerate(actual, 1):
            row.append(min(row[-1]+1, previous[j]+1, previous[j-1]+(target != char)))
        previous = row
    return previous[-1]


def evaluate(manifest: Path, split: str, methods: list[str]) -> list[dict]:
    records = []
    for number, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        label = json.loads(line)
        if label["split"] != split:
            continue
        expected = re.sub(r"[^A-Z0-9]", "", label["plate"].upper())
        box = label["bbox"]
        if not expected or len(box) != 4 or min(box[:2]) < 0 or min(box[2:]) <= 0:
            raise ValueError(f"Nhãn sai tai dong {number}.")
        image = read_image(manifest.parent / label["image"])
        if box[0]+box[2] > image.shape[1] or box[1]+box[3] > image.shape[0]:
            raise ValueError(f"Toa do vuot kich thuoc anh tai dong {number}.")

        candidates = locate_plates(image)
        top_iou = box_iou(candidates[0].as_list(), box) if candidates else 0.0
        for method in methods:
            start = perf_counter()
            detections = analyze(image, method)
            elapsed_ms = (perf_counter()-start)*1000
            predicted = detections[0] if detections else None
            overlap = box_iou(predicted.box.as_list(), box) if predicted else 0.0
            text = predicted.text if predicted else ""
            # Chỉ tính OCR đúng nếu kết quả cũng thuộc đúng vùng biển có nhãn.
            scored = text if overlap >= 0.5 else ""
            records.append({"image": label["image"], "source": label.get("source", ""),
                            "method": method, "expected": expected, "predicted": text,
                            "top_detection_iou": top_iou, "pipeline_iou": overlap,
                            "exact": scored == expected, "edit_errors": edit_distance(expected, scored),
                            "characters": len(expected), "elapsed_ms": round(elapsed_ms, 3)})
    if not records:
        raise ValueError(f"Khong co nhan trong tap {split!r}.")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["template", "hog"])
    parser.add_argument("--output", type=Path, default=Path("results/evaluation.csv"))
    args = parser.parse_args()

    records = evaluate(args.manifest, args.split, list(dict.fromkeys(args.methods)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for method in dict.fromkeys(args.methods):
        rows = [row for row in records if row["method"] == method]
        cer = sum(row["edit_errors"] for row in rows) / sum(row["characters"] for row in rows)
        print(json.dumps({
            "method": method, "images": len(rows),
            "mean_detector_iou": round(mean(row["top_detection_iou"] for row in rows), 4),
            "detector_iou_ge_0_5": round(mean(row["top_detection_iou"] >= 0.5 for row in rows), 4),
            "mean_pipeline_iou": round(mean(row["pipeline_iou"] for row in rows), 4),
            "plate_exact": round(mean(row["exact"] for row in rows), 4),
            "character_error_rate": round(cer, 4),
            "character_accuracy": round(max(0, 1-cer), 4),
            "mean_ms": round(mean(row["elapsed_ms"] for row in rows), 3),
        }))
    print(f"CSV: {args.output}")


if __name__ == "__main__":
    main()
