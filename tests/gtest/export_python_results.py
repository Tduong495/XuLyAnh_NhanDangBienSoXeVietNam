"""Xuất kết quả từ các hàm thực của dự án cho GoogleTest đối chiếu."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.detection import box_iou
from src.preprocessing import rectangular_minmax_numpy, sobel_vertical_edges_numpy
from src.recognition import normalize_plate


def export(destination: Path) -> None:
    grid = np.array([[9, 1, 5, 2], [3, 7, 4, 8], [6, 2, 0, 5]], dtype=np.uint8)
    ramp = np.tile(np.array([0, 10, 20, 30], dtype=np.uint8), (3, 1))

    rows = [
        ("erosion", rectangular_minmax_numpy(grid, 3, 1, "min").ravel()),
        ("dilation", rectangular_minmax_numpy(grid, 1, 3, "max").ravel()),
        ("sobel", sobel_vertical_edges_numpy(ramp).ravel()),
        ("iou", [
            box_iou([0, 0, 10, 10], [0, 0, 10, 10]),
            box_iou([0, 0, 10, 10], [5, 0, 10, 10]),
            box_iou([0, 0, 10, 10], [10, 0, 10, 10]),
        ]),
    ]
    for case, sample in (("ocr_digits", "3DF-12B45"), ("ocr_series", "30012345"),
                         ("ocr_invalid_region", "00F12345")):
        normalized, valid = normalize_plate(sample)
        rows.append((case, [normalized, int(valid)]))

    destination.write_text("".join(f"{key} {' '.join(map(str, values))}\n" for key, values in rows),
                           encoding="ascii")


if __name__ == "__main__":
    export(Path(sys.argv[1]))
