"""Kiem chung Sobel, top-hat va closing NumPy so voi OpenCV."""

import cv2
import numpy as np

from src.preprocessing import closing_numpy, sobel_vertical_edges_numpy, top_hat_numpy


def main() -> None:
    rng = np.random.default_rng(14)
    image = rng.integers(0, 256, size=(80, 120), dtype=np.uint8)

    tests = {
        "Sobel Gx": (
            sobel_vertical_edges_numpy(image),
            cv2.convertScaleAbs(cv2.Sobel(image, cv2.CV_16S, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)),
        ),
        "Top-hat 9x3": (
            top_hat_numpy(image),
            cv2.morphologyEx(image, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)), borderType=cv2.BORDER_REPLICATE),
        ),
        "Closing 13x3": (
            closing_numpy(image),
            cv2.morphologyEx(image, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3)), borderType=cv2.BORDER_REPLICATE),
        ),
    }
    for name, (ours, reference) in tests.items():
        diff = np.abs(ours.astype(np.int16) - reference.astype(np.int16))
        print(f"{name}: sai so max = {diff.max()}, MSE = {np.mean(diff.astype(np.float64) ** 2):.6f}")
        assert np.array_equal(ours, reference), f"Sai khac voi OpenCV: {name}"
    print("PASS: Ca 3 phep toan NumPy trung voi OpenCV tren anh kiem chung.")


if __name__ == "__main__":
    main()
