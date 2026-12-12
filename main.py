"""Doc anh hoac camera, tien xu ly va nhan dang bien so."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import cv2
import numpy as np

from src.preprocessing import preprocess
from src.pipeline import analyze, annotate

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def read_image(path: Path) -> np.ndarray:
    """Doc anh, ho tro duong dan tieng Viet tren Windows."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, ValueError):
        img = None
    if img is None:
        raise RuntimeError(f"Khong doc duoc anh: {path}")
    return img


def save_png(path: Path, image: np.ndarray) -> None:
    """Luu anh PNG, ho tro duong dan tieng Viet tren Windows."""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Khong the ma hoa file: {path}")
    encoded.tofile(str(path))


def fit_in_panel(image: np.ndarray, label: str, width: int = 480, height: int = 280) -> np.ndarray:
    """Tao o anh co tieu de, khong lam meo ti le anh."""
    panel = np.full((height, width, 3), 35, dtype=np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    ih, iw = image.shape[:2]
    factor = min((width - 24) / iw, (height - 50) / ih)
    new_w, new_h = max(1, int(iw * factor)), max(1, int(ih * factor))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    x0 = (width - new_w) // 2
    y0 = 40 + (height - 45 - new_h) // 2
    panel[y0:y0 + new_h, x0:x0 + new_w] = resized
    cv2.putText(panel, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def make_contact_sheet(images: dict[str, np.ndarray]) -> np.ndarray:
    """Tao anh tong hop 3 dong x 2 cot cho cac buoc xu ly."""
    tiles = [fit_in_panel(img, name) for name, img in images.items()]
    return cv2.vconcat([cv2.hconcat(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])


def run_pipeline(img: np.ndarray, display: bool = True) -> Path:
    """Chay pipeline va luu du lieu vao results/<thoi_gian>/."""
    # Giam anh qua lon de demo nhe hon; giu nguyen ti le.
    h, w = img.shape[:2]
    if max(h, w) > 1280:
        factor = 1280 / max(h, w)
        img = cv2.resize(img, (round(w * factor), round(h * factor)), interpolation=cv2.INTER_AREA)

    images = preprocess(img)
    tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = RESULTS / tag
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, result in images.items():
        save_png(output_dir / f"{name}.png", result)
    preview = make_contact_sheet(images)
    save_png(output_dir / "00_tong_hop.png", preview)

    plates = analyze(img)
    if plates:
        save_png(output_dir / "07_vi_tri_bien_so.png", annotate(img, plates))
        for index, plate in enumerate(plates):
            filename = "08_anh_cat_bien_so.png" if index == 0 else f"08_anh_cat_bien_so_{index+1}.png"
            save_png(output_dir / filename, plate.crop)
            print(f"Bien so: {plate.text or '(chua doc duoc)'} | Dung mau cu phap: {plate.syntax_ok}")
    else:
        print("Khong tim thay ung vien bien so.")
    print(f"Ket qua: {output_dir}")
    if display:
        cv2.namedWindow("Ket qua tien xu ly - nhan phim bat ky de dong", cv2.WINDOW_NORMAL)
        cv2.imshow("Ket qua tien xu ly - nhan phim bat ky de dong", preview)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return output_dir


def choose_image_dialog() -> Path | None:
    """Mo hop thoai chon anh neu nguoi dung khong truyen --image."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    file_name = filedialog.askopenfilename(
        title="Chon anh xe de thu nghiem", filetypes=[("Anh", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tat ca", "*.*")]
    )
    root.destroy()
    return Path(file_name) if file_name else None


def run_camera(index: int) -> None:
    """Mo camera, phim S xu ly khung hinh, Q/ESC thoat."""
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened() and sys.platform == "win32":
        cap.release()
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Khong mo duoc camera {index}. Thu --camera 1 hoac --camera 2.")

    print("Camera mo thanh cong. Bam S de luu/xu ly 1 khung hinh, Q hoac Esc de thoat.")
    cv2.namedWindow("Camera - S: chup & xu ly | Q: thoat", cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Khong doc duoc khung hinh, dang dung camera.")
                break
            cv2.imshow("Camera - S: chup & xu ly | Q: thoat", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("s"), ord("S")):
                # Chi luu va xu ly; giu video tiep tuc hoat dong.
                folder = run_pipeline(frame, display=False)
                preview = read_image(folder / "00_tong_hop.png")
                cv2.namedWindow("Anh vua xu ly", cv2.WINDOW_NORMAL)
                cv2.imshow("Anh vua xu ly", preview)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="De tai 14 - Nhan dang bien so xe Viet Nam")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--image", type=Path, help="Duong dan anh xe, vi du: data/images/xe.jpg")
    mode.add_argument("--camera", type=int, nargs="?", const=0, help="Mo camera (mac dinh 0).")
    parser.add_argument("--no-display", action="store_true", help="Chi luu anh, khong hien cua so.")
    args = parser.parse_args()

    try:
        if args.camera is not None:
            if args.no_display:
                parser.error("--no-display khong duoc su dung cung --camera")
            run_camera(args.camera)
        else:
            path = args.image or choose_image_dialog()
            if path is None:
                print("Ban chua chon anh.")
                return
            run_pipeline(read_image(path), display=not args.no_display)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"LOI: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
