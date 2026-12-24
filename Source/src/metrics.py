"""Các chỉ số đánh giá chất lượng ảnh và độ tương đồng thủy vân."""

from __future__ import annotations

import numpy as np


EPSILON: float = 1e-10


def calculate_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """Tính tỷ số tín hiệu trên nhiễu đỉnh giữa hai ảnh.

    Args:
        img1: Ảnh tham chiếu.
        img2: Ảnh cần đánh giá, có cùng kích thước với ảnh tham chiếu.

    Returns:
        Giá trị PSNR tính bằng decibel. Hai ảnh giống hệt nhau trả về 100.0.

    Raises:
        ValueError: Khi hai ảnh không cùng hình dạng.
    """
    if img1.shape != img2.shape:
        raise ValueError("Hai ảnh phải có cùng kích thước để tính PSNR.")

    image1 = np.asarray(img1, dtype=np.float64)
    image2 = np.asarray(img2, dtype=np.float64)
    mse = np.mean((image1 - image2) ** 2)
    if mse == 0:
        return 100.0
    return float(20 * np.log10(255.0 / np.sqrt(mse)))


def calculate_nc(wm_original: np.ndarray, wm_extracted: np.ndarray) -> float:
    """Tính hệ số tương quan chuẩn hóa giữa hai thủy vân.

    Args:
        wm_original: Thủy vân tham chiếu.
        wm_extracted: Thủy vân được trích xuất và khôi phục.

    Returns:
        Hệ số tương quan chuẩn hóa dưới dạng số thực.

    Raises:
        ValueError: Khi hai thủy vân có số phần tử khác nhau.
    """
    w1 = np.asarray(wm_original, dtype=np.float64).reshape(-1)
    w2 = np.asarray(wm_extracted, dtype=np.float64).reshape(-1)
    if w1.size != w2.size:
        raise ValueError("Hai thủy vân phải có cùng số phần tử để tính NC.")

    numerator = np.sum(w1 * w2)
    denominator = np.sqrt(np.sum(w1**2)) * np.sqrt(np.sum(w2**2)) + EPSILON
    return float(numerator / denominator)
