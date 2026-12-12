"""Khoanh biển số và lưu nhãn JSONL dùng trực tiếp với evaluate.py."""

import argparse
import json
from pathlib import Path
import re

import cv2

from main import read_image

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def choose_box(image):
    height, width = image.shape[:2]
    scale = min(1.0, 1100 / width, 700 / height)
    sw, sh = max(1, round(width * scale)), max(1, round(height * scale))
    preview = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
    title = "Khoanh bien so - Enter de chon, C de bo qua"
    try:
        x, y, w, h = cv2.selectROI(title, preview, showCrosshair=True)
    finally:
        cv2.destroyAllWindows()
    if w <= 0 or h <= 0:
        return None
    left, top = round(x * width / sw), round(y * height / sh)
    right, bottom = round((x + w) * width / sw), round((y + h) * height / sh)
    return [left, top, right - left, bottom - top]


def capture_metadata() -> dict[str, str]:
    fields = (
        ("layout", "Loai bien", ("mot-dong", "hai-dong")),
        ("lighting", "Anh sang", ("ngay", "toi", "choi")),
        ("angle", "Goc chup", ("thang", "nghieng")),
    )
    record = {}
    for key, title, values in fields:
        choices = ", ".join(f"{index}={value}" for index, value in enumerate(values, 1))
        while True:
            answer = input(f"{title} ({choices}, Enter bo qua): ").strip()
            if not answer:
                break
            if answer in {str(index) for index in range(1, len(values) + 1)}:
                record[key] = values[int(answer) - 1]
                break
            print("Chon mot so trong danh sach.")
    return record


def annotate(folder: Path, manifest: Path, split: str, metadata: bool = False) -> int:
    root = manifest.parent.resolve()
    images = sorted(p.resolve() for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)
    if not images:
        raise ValueError(f"Khong tim thay anh trong {folder}.")
    if any(not path.is_relative_to(root) for path in images):
        raise ValueError(f"Thu muc anh phai nam ben duoi thu muc nhan: {root}.")
    names = [(path, path.relative_to(root).as_posix()) for path in images]
    records = []
    if manifest.exists():
        records = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines()
                   if line.strip()]
    labeled = {row["image"] for row in records}
    added = 0
    for path, name in names:
        if name in labeled:
            continue
        print(f"Anh: {name}", flush=True)
        box = choose_box(read_image(path))
        if box is None:
            continue
        while True:
            entry = input("Nhap chuoi bien so (Enter bo qua, Q de thoat): ").strip().upper()
            if entry == "Q":
                return added
            text = re.sub(r"[\s.-]", "", entry)
            if not text or re.fullmatch(r"[A-Z0-9]+", text):
                break
            print("Chi nhap chu, so, khoang trang, dau cham hoac gach ngang.")
        if not text:
            continue
        record = {"image": name, "bbox": box, "plate": text, "split": split, "source": "tu-chup"}
        if metadata:
            record.update(capture_metadata())
        records.append(record)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        temporary = manifest.with_suffix(manifest.suffix + ".tmp")
        temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
                             encoding="utf-8")
        temporary.replace(manifest)
        labeled.add(name)
        added += 1
    return added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Thu muc anh nam ben duoi thu muc chua nhan")
    parser.add_argument("--output", type=Path, default=Path("data/private/labels.jsonl"))
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--metadata", action="store_true", help="Nhap them loai bien, anh sang va goc chup")
    args = parser.parse_args()
    added = annotate(args.folder, args.output, args.split, args.metadata)
    print(f"Da luu {added} nhan moi: {args.output}")


if __name__ == "__main__":
    main()
