"""Kiểm chứng ví dụ tính tay và đo thời gian NumPy so với OpenCV."""

import argparse
from functools import partial
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from src.preprocessing import (
    closing_numpy,
    rectangular_minmax_numpy,
    sobel_vertical_edges_numpy,
    top_hat_numpy,
)


def check_worked_examples() -> None:
    """Đối chiếu các ma trận kỳ vọng trong docs/theory.md."""
    image = np.array([[1, 2, 1], [2, 9, 2], [1, 2, 1]], dtype=np.uint8)
    np.testing.assert_array_equal(rectangular_minmax_numpy(image, 3, 3, "min"), np.ones_like(image))
    np.testing.assert_array_equal(rectangular_minmax_numpy(image, 3, 3, "max"), np.full_like(image, 9))
    np.testing.assert_array_equal(closing_numpy(image, 3, 3), np.full_like(image, 9))
    np.testing.assert_array_equal(
        top_hat_numpy(image, 3, 3),
        np.array([[0, 1, 0], [1, 8, 1], [0, 1, 0]], dtype=np.uint8),
    )
    ramp = np.tile(np.array([10, 20, 30], dtype=np.uint8), (3, 1))
    np.testing.assert_array_equal(
        sobel_vertical_edges_numpy(ramp),
        np.tile(np.array([0, 80, 0], dtype=np.uint8), (3, 1)),
    )


def sobel_opencv(image: np.ndarray) -> np.ndarray:
    gradient = cv2.Sobel(image, cv2.CV_16S, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    return cv2.convertScaleAbs(gradient)


def timed_median(function, image: np.ndarray, repeats: int) -> float:
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        function(image)
        samples.append((perf_counter() - start) * 1000)
    return median(samples)


def benchmark(image: np.ndarray, repeats: int) -> None:
    kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3))
    border = cv2.BORDER_REPLICATE
    cases = [
        ("Sobel Gx 3x3", sobel_vertical_edges_numpy, sobel_opencv),
        ("Erosion 9x3", partial(rectangular_minmax_numpy, kernel_width=9, kernel_height=3, operation="min"),
         partial(cv2.erode, kernel=kernel_small, borderType=border)),
        ("Dilation 9x3", partial(rectangular_minmax_numpy, kernel_width=9, kernel_height=3, operation="max"),
         partial(cv2.dilate, kernel=kernel_small, borderType=border)),
        ("Top-hat 9x3", top_hat_numpy,
         partial(cv2.morphologyEx, op=cv2.MORPH_TOPHAT, kernel=kernel_small, borderType=border)),
        ("Closing 13x3", closing_numpy,
         partial(cv2.morphologyEx, op=cv2.MORPH_CLOSE, kernel=kernel_close, borderType=border)),
    ]
    print(f"NumPy {np.__version__}, OpenCV {cv2.__version__}, "
          f"anh {image.shape[0]}x{image.shape[1]}, {repeats} lan do")
    print(f"{'Phep toan':<18} {'Sai so max':>10} {'MSE':>12} {'NumPy (ms)':>12} {'OpenCV (ms)':>12}")
    for name, ours, reference in cases:
        actual = ours(image)
        expected = reference(image)
        difference = actual.astype(np.int16) - expected.astype(np.int16)
        maximum = int(np.abs(difference).max())
        mse = float(np.mean(np.square(difference.astype(np.float64))))
        numpy_ms = timed_median(ours, image, repeats)
        opencv_ms = timed_median(reference, image, repeats)
        print(f"{name:<18} {maximum:>10} {mse:>12.6f} {numpy_ms:>12.3f} {opencv_ms:>12.3f}")
        np.testing.assert_array_equal(actual, expected, err_msg=f"Sai khac voi OpenCV: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=20, help="So lan do moi phep toan")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats phai lon hon hoac bang 1")

    check_worked_examples()
    print("PASS: Vi du tinh tay ve hinh thai hoc va Sobel.")
    image = np.random.default_rng(14).integers(0, 256, size=(480, 640), dtype=np.uint8)
    benchmark(image, args.repeats)
    print("PASS: Ca 5 phep toan trung khop OpenCV.")


if __name__ == "__main__":
    main()
