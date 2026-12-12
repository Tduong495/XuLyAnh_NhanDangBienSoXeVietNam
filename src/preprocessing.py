"""Tien xu ly, Sobel va hinh thai hoc tu cai dat bang NumPy."""

from __future__ import annotations

import cv2
import numpy as np


def sobel_vertical_edges_numpy(gray: np.ndarray) -> np.ndarray:
    """Phat hien BIEN DOC bang Sobel Gx 3x3 tu NumPy.

    Dau vao: anh xam uint8 MxN.
    Dau ra: anh cuong do bien uint8 MxN, mien [0, 255].
    Xu ly bien theo BORDER_REFLECT_101 cua OpenCV.
    """
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Sobel can anh xam 2 chieu, dtype uint8.")
    img = np.pad(gray.astype(np.int16), 1, mode="reflect")
    left = img[:-2, :-2] + 2 * img[1:-1, :-2] + img[2:, :-2]
    right = img[:-2, 2:] + 2 * img[1:-1, 2:] + img[2:, 2:]
    gx = right - left
    return np.clip(np.abs(gx), 0, 255).astype(np.uint8)


def rectangular_minmax_numpy(
    gray: np.ndarray, kernel_width: int, kernel_height: int, operation: str
) -> np.ndarray:
    """Erosion (min) hoac dilation (max) voi kernel chu nhat, chi su dung NumPy.

    Dau vao: anh xam uint8 MxN, kich thuoc kernel le, operation='min'/'max'.
    Dau ra: anh uint8 MxN; bien xu ly theo replicate/edge.
    """
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Phep hinh thai yeu cau anh xam uint8.")
    if kernel_width < 1 or kernel_height < 1 or kernel_width % 2 == 0 or kernel_height % 2 == 0:
        raise ValueError("Kich thuoc kernel phai la so le duong.")
    if operation not in ("min", "max"):
        raise ValueError("operation phai la 'min' hoac 'max'.")

    # Min/max tren kernel chu nhat tach thanh hai lan quet 1D cung kieu bien.
    reduction = np.minimum if operation == "min" else np.maximum
    height, width = gray.shape
    px, py = kernel_width // 2, kernel_height // 2

    horizontal = gray.copy()
    padded = np.pad(gray, ((0, 0), (px, px)), mode="edge")
    for offset in range(kernel_width):
        reduction(horizontal, padded[:, offset:offset+width], out=horizontal)

    result = horizontal.copy()
    padded = np.pad(horizontal, ((py, py), (0, 0)), mode="edge")
    for offset in range(kernel_height):
        reduction(result, padded[offset:offset+height], out=result)
    return result


def top_hat_numpy(gray: np.ndarray, kernel_width: int = 9, kernel_height: int = 3) -> np.ndarray:
    """White top-hat = anh goc - opening, voi opening = dilation(erosion)."""
    eroded = rectangular_minmax_numpy(gray, kernel_width, kernel_height, "min")
    opened = rectangular_minmax_numpy(eroded, kernel_width, kernel_height, "max")
    return np.maximum(gray.astype(np.int16) - opened, 0).astype(np.uint8)


def closing_numpy(gray: np.ndarray, kernel_width: int = 13, kernel_height: int = 3) -> np.ndarray:
    """Closing = erosion(dilation), noi cac vung bi dut gan nhau."""
    dilated = rectangular_minmax_numpy(gray, kernel_width, kernel_height, "max")
    return rectangular_minmax_numpy(dilated, kernel_width, kernel_height, "min")


def preprocess(image_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Xu ly anh BGR; tra ve cac anh trung gian de hoc/so sanh.

    Dinh vi va nhan dang duoc goi rieng tu src.pipeline.
    """
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Can mot anh BGR 3 kenh hop le.")
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.GaussianBlur(gray, (5, 5), sigmaX=0)
    edges = sobel_vertical_edges_numpy(denoised)
    top_hat = top_hat_numpy(denoised)
    closed_edges = closing_numpy(edges)
    return {
        "01_anh_goc": image_bgr,
        "02_anh_xam": gray,
        "03_loc_nhieu": denoised,
        "04_bien_doc_numpy": edges,
        "05_top_hat_numpy": top_hat,
        "06_closing_numpy": closed_edges,
    }
