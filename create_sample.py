"""Tao anh gia lap chi de KIEM TRA chuong trinh, KHONG dung lam du lieu danh gia."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
img = np.full((480, 800, 3), (190, 180, 160), dtype=np.uint8)
cv2.rectangle(img, (130, 115), (670, 370), (55, 75, 100), -1)
cv2.rectangle(img, (180, 165), (620, 275), (90, 110, 132), -1)
cv2.rectangle(img, (290, 300), (510, 352), (242, 242, 242), -1)
cv2.rectangle(img, (290, 300), (510, 352), (40, 40, 40), 2)
cv2.putText(img, "30F-123.45", (301, 337), cv2.FONT_HERSHEY_SIMPLEX, 0.84, (20, 20, 20), 2, cv2.LINE_AA)
path = ROOT / "data" / "images" / "anh_gia_lap.png"
path.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(path), img)
print(f"Tao anh gia lap thanh cong: {path}")
