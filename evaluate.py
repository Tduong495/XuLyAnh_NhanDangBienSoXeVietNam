"""Đánh giá theo JSONL, mỗi dòng là một ảnh với một biển số có nhãn."""

import argparse
from collections import Counter, defaultdict
import csv
from html import escape
import json
import math
from pathlib import Path
import platform
import re
from statistics import mean
from time import perf_counter

import cv2
import numpy as np

from main import read_image
from src.detection import box_iou, locate_plates
from src.pipeline import analyze
from src.recognition import METHODS, prototypes

IOU_THRESHOLD = 0.5
GROUP_COLUMNS = ("source", "lighting", "angle", "layout")
FAILURE_NOTES = {
    "no_candidate": "Bộ định vị không tạo được khung ứng viên nào.",
    "missed_localization": "Không có khung ứng viên nào đạt IoU ≥ 0,5.",
    "candidate_not_selected": "Có ứng viên đúng vị trí, nhưng kết quả đứng đầu không chọn đúng khung.",
    "empty_ocr": "Khung đúng vị trí, nhưng OCR không trả về ký tự.",
    "wrong_ocr": "Khung đúng vị trí, nhưng chuỗi OCR khác nhãn chuẩn.",
}


def edit_distance(expected: str, actual: str) -> int:
    previous = list(range(len(actual) + 1))
    for i, target in enumerate(expected, 1):
        row = [i]
        for j, char in enumerate(actual, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (target != char)))
        previous = row
    return previous[-1]


def read_labels(manifest: Path, split: str):
    for number, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            label = json.loads(line)
            if not isinstance(label, dict) or not isinstance(label.get("split"), str):
                raise ValueError("thiếu split")
            if label["split"] != split:
                continue
            expected = re.sub(r"[^A-Z0-9]", "", label["plate"].upper())
            box = label["bbox"]
            if not isinstance(label["image"], str) or not label["image"].strip():
                raise ValueError("thiếu đường dẫn ảnh")
            if (not expected or not isinstance(box, list) or len(box) != 4
                    or any(type(value) not in (int, float) or not math.isfinite(value) for value in box)
                    or min(box[:2]) < 0 or min(box[2:]) <= 0):
                raise ValueError("chuỗi biển hoặc bbox không hợp lệ")
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError(f"Nhãn sai tại dòng {number} của {manifest}: {exc}") from exc
        yield number, label, expected, box


def failure_stage(proposal_count: int, best_iou: float, overlap: float,
                  text: str, expected: str) -> str:
    if overlap >= IOU_THRESHOLD:
        if not text:
            return "empty_ocr"
        return "" if text == expected else "wrong_ocr"
    if not proposal_count:
        return "no_candidate"
    if best_iou < IOU_THRESHOLD:
        return "missed_localization"
    return "candidate_not_selected"


def evaluate(manifest: Path, split: str, methods: list[str]) -> list[dict]:
    records = []
    for number, label, expected, box in read_labels(manifest, split):
        image = read_image(manifest.parent / label["image"])
        height, width = image.shape[:2]
        if box[0] + box[2] > width or box[1] + box[3] > height:
            raise ValueError(f"Tọa độ vượt kích thước ảnh tại dòng {number} của {manifest}.")

        candidates = locate_plates(image)
        candidate_ious = [box_iou(candidate.as_list(), box) for candidate in candidates]
        top_iou = candidate_ious[0] if candidate_ious else 0.0
        best_iou = max(candidate_ious, default=0.0)
        for method in methods:
            start = perf_counter()
            detections = analyze(image, method)
            elapsed_ms = (perf_counter() - start) * 1000
            predicted = detections[0] if detections else None
            predicted_box = predicted.box.as_list() if predicted else None
            overlap = box_iou(predicted_box, box) if predicted_box is not None else 0.0
            text = predicted.text if predicted else ""
            matched = overlap >= IOU_THRESHOLD
            scored = text if matched else ""
            failure = failure_stage(len(candidates), best_iou, overlap, text, expected)
            records.append({
                "image": label["image"], "source": label.get("source") or "", "method": method,
                "expected": expected, "predicted": text, "top_detection_iou": top_iou,
                "pipeline_iou": overlap, "exact": scored == expected,
                "edit_errors": edit_distance(expected, scored), "characters": len(expected),
                "elapsed_ms": round(elapsed_ms, 3),
                "lighting": label.get("lighting") or "", "angle": label.get("angle") or "",
                "layout": label.get("layout") or "", "width": width, "height": height,
                "expected_box": box, "predicted_box": predicted_box, "matched": matched,
                "best_candidate_iou": best_iou, "proposal_count": len(candidates),
                "failure": failure,
            })
    if not records:
        raise ValueError(f"Không có nhãn trong tập {split!r}.")
    return records


def metrics(rows: list[dict]) -> dict:
    cer = sum(row["edit_errors"] for row in rows) / sum(row["characters"] for row in rows)
    matched = [row for row in rows if row["matched"]]
    return {
        "images": len(rows),
        "mean_detector_iou": round(mean(row["top_detection_iou"] for row in rows), 4),
        "detector_iou_ge_0_5": round(mean(row["top_detection_iou"] >= IOU_THRESHOLD for row in rows), 4),
        "any_candidate_iou_ge_0_5": round(
            mean(row["best_candidate_iou"] >= IOU_THRESHOLD for row in rows), 4
        ),
        "mean_pipeline_iou": round(mean(row["pipeline_iou"] for row in rows), 4),
        "pipeline_iou_ge_0_5": round(len(matched) / len(rows), 4),
        "plate_exact": round(mean(row["exact"] for row in rows), 4),
        "ocr_exact_on_matched": round(mean(row["exact"] for row in matched), 4) if matched else None,
        "character_error_rate": round(cer, 4),
        "character_accuracy": round(max(0, 1 - cer), 4),
        "mean_ms": round(mean(row["elapsed_ms"] for row in rows), 3),
    }


def group_metrics(records: list[dict]) -> tuple[list[dict], list[dict]]:
    partitions = defaultdict(list)
    for row in records:
        partitions[(row["method"], "", "")].append(row)
        for field in GROUP_COLUMNS:
            value = str(row[field]).strip()
            if value:
                partitions[(row["method"], field, value)].append(row)
    overall, groups = [], []
    for (method, field, value), rows in partitions.items():
        summary = metrics(rows)
        if field:
            groups.append({"method": method, "group": field, "value": value, **summary})
        else:
            overall.append({"method": method, **summary})
    return overall, groups


def representative_failures(records: list[dict]) -> list[dict]:
    """Ưu tiên lỗi ở các giai đoạn khác nhau và chọn tối đa một hàng mỗi ảnh."""
    figures, seen_images = [], set()
    for new_stage in (True, False):
        for row in records:
            failure = row["failure"]
            if not failure or row["image"] in seen_images:
                continue
            if new_stage and any(selected["failure"] == failure for selected in figures):
                continue
            figures.append({"case": len(figures) + 1, **row, "diagnosis": FAILURE_NOTES[failure]})
            seen_images.add(row["image"])
            if len(figures) == 3:
                return figures
    return figures


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields if fields is not None else list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_html(split: str, overall: list[dict], failures: list[dict]) -> str:
    bars = []
    for row in overall:
        name = escape(row["method"])
        bars.append(f"<h3>{name} · {row['images']} ảnh</h3>")
        for field, label in (("pipeline_iou_ge_0_5", "Định vị đạt ngưỡng"),
                             ("plate_exact", "Nhận dạng đúng cả biển")):
            rate = row[field]
            bars.append(
                f'<p>{label} <progress value="{rate}" max="1"></progress> <strong>{rate:.1%}</strong></p>'
            )
        bars.append(f"<p>CER {row['character_error_rate']:.1%} · "
                    f"Thời gian trung bình {row['mean_ms']:.1f} ms/ảnh</p>")
    cases = "".join(
        f"<li>Ca {row['case']} · {escape(row['method'])} · IoU {row['pipeline_iou']:.2f}. "
        f"{escape(row['diagnosis'])}</li>" for row in failures
    )
    failure_section = f"<ol>{cases}</ol>" if cases else "<p>Không có ca sai trong lần chạy này.</p>"
    return f"""<!doctype html>
<html lang="vi">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>Đánh giá nhận dạng biển số</title>
<style>
body {{font: 16px system-ui,sans-serif;max-width: 48rem;margin: 2rem auto;padding: 0 1rem;color: #122c36}}
p {{line-height: 1.5}}
progress {{width: 11rem;vertical-align: middle;accent-color: #166b64}}
</style>
<h1>Đánh giá nhận dạng biển số</h1>
<p>Tập {escape(split)} · Ngưỡng IoU 0,5</p>
<h2>Kết quả theo phương pháp</h2>
{''.join(bars)}
<h2>Ca lỗi đại diện</h2>
{failure_section}
<p>Chi tiết các ca lỗi và số liệu so sánh theo nhóm nằm trong tệp CSV.</p>
</html>
"""


def write_report(directory: Path, split: str, records: list[dict],
                 overall: list[dict], groups: list[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    failures = representative_failures(records)
    summary = {
        "split": split,
        "iou_threshold": IOU_THRESHOLD,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
        },
        "methods": overall,
        "failures_by_method": {
            method["method"]: dict(Counter(
                row["failure"] for row in records if row["method"] == method["method"] and row["failure"]
            )) for method in overall
        },
    }
    (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    metric_fields = [key for key in overall[0] if key != "method"]
    write_csv(directory / "groups.csv", groups, ["method", "group", "value", *metric_fields])
    write_csv(directory / "failures.csv", failures, ["case", *records[0], "diagnosis"])
    (directory / "report.html").write_text(render_html(split, overall, failures), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["template", "hog"])
    parser.add_argument("--output", type=Path, default=Path("results/evaluation.csv"))
    parser.add_argument("--report-dir", type=Path,
                        help="Xuất thêm JSON tổng hợp, CSV theo nhóm và trang HTML")
    args = parser.parse_args()

    methods = list(dict.fromkeys(args.methods))
    if any(method in ("template", "hog") for method in methods):
        prototypes()
    records = evaluate(args.manifest, args.split, methods)
    write_csv(args.output, records)
    overall, groups = group_metrics(records)
    for summary in overall:
        print(json.dumps(summary))
    print(f"CSV: {args.output}")
    if args.report_dir:
        write_report(args.report_dir, args.split, records, overall, groups)
        print(f"Report: {args.report_dir / 'report.html'}")


if __name__ == "__main__":
    main()
