"""Mã hóa và giải mã ảnh bằng phép biến đổi Arnold dạng rời rạc."""

from __future__ import annotations

import numpy as np


def arnold_transform(img: np.ndarray, iterations: int) -> np.ndarray:
    """Xáo trộn ảnh vuông bằng phép biến đổi Arnold có vector hóa NumPy.

    Args:
        img: Ảnh vuông hai chiều hoặc ảnh vuông có các kênh màu.
        iterations: Số lần lặp phép biến đổi, phải không âm.

    Returns:
        Bản sao ảnh sau khi được xáo trộn.

    Raises:
        ValueError: Khi ảnh không vuông hoặc số lần lặp âm.
    """
    if img.ndim < 2:
        raise ValueError("Ảnh Arnold phải có ít nhất hai chiều.")
    height, width = img.shape[:2]
    if height != width:
        raise ValueError("Biến đổi Arnold yêu cầu ảnh ma trận vuông (h == w).")
    if iterations < 0:
        raise ValueError("Số lần lặp Arnold không được âm.")

    y, x = np.indices((height, width))
    new_x = (x + y) % width
    new_y = (x + 2 * y) % height
    current = img.copy()
    for _ in range(iterations):
        encoded = np.empty_like(current)
        encoded[new_y, new_x] = current[y, x]
        current = encoded
    return current


def inverse_arnold_transform(img: np.ndarray, iterations: int) -> np.ndarray:
    """Khôi phục ảnh đã xáo trộn bằng phép biến đổi Arnold nghịch đảo.

    Args:
        img: Ảnh vuông đã được mã hóa Arnold.
        iterations: Số lần lặp nghịch đảo, phải bằng số lần mã hóa.

    Returns:
        Bản sao ảnh đã được giải mã.

    Raises:
        ValueError: Khi ảnh không vuông hoặc số lần lặp âm.
    """
    if img.ndim < 2:
        raise ValueError("Ảnh Arnold phải có ít nhất hai chiều.")
    height, width = img.shape[:2]
    if height != width:
        raise ValueError("Biến đổi Arnold yêu cầu ảnh ma trận vuông (h == w).")
    if iterations < 0:
        raise ValueError("Số lần lặp Arnold không được âm.")

    y, x = np.indices((height, width))
    orig_x = (2 * x - y) % width
    orig_y = (-x + y) % height
    current = img.copy()
    for _ in range(iterations):
        decoded = np.empty_like(current)
        decoded[orig_y, orig_x] = current[y, x]
        current = decoded
    return current
