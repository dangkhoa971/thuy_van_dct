"""Các phép tấn công thường dùng để đánh giá độ bền thủy vân."""

from __future__ import annotations

import cv2
import numpy as np


def jpeg_compression(img: np.ndarray, quality: int = 30) -> np.ndarray:
    """Nén ảnh bằng JPEG rồi giải mã về ảnh uint8.

    Args:
        img: Ảnh đầu vào dạng uint8, có thể là ảnh xám hoặc ảnh màu BGR.
        quality: Chất lượng JPEG trong khoảng từ 0 đến 100.

    Returns:
        Ảnh sau khi nén JPEG và giải mã, có kiểu uint8.

    Raises:
        ValueError: Khi ảnh không phải uint8, chất lượng không hợp lệ hoặc
            OpenCV không mã hóa/giải mã được ảnh.
    """
    if img.dtype != np.uint8:
        raise ValueError("Ảnh đầu vào JPEG phải có kiểu np.uint8.")
    if not 0 <= quality <= 100:
        raise ValueError("Chất lượng JPEG phải nằm trong khoảng 0 đến 100.")

    success, encoded = cv2.imencode(
        ".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    if not success:
        raise ValueError("OpenCV không thể mã hóa ảnh thành JPEG.")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError("OpenCV không thể giải mã ảnh JPEG vừa tạo.")
    return np.clip(decoded, 0, 255).astype(np.uint8)


def gaussian_noise(img: np.ndarray, var: float = 200.0) -> np.ndarray:
    """Cộng nhiễu Gaussian cộng tính vào ảnh.

    Args:
        img: Ảnh đầu vào dạng uint8, có thể là ảnh xám hoặc ảnh màu BGR.
        var: Phương sai của nhiễu Gaussian, không âm.

    Returns:
        Ảnh sau khi thêm nhiễu và giới hạn về miền uint8.

    Raises:
        ValueError: Khi ảnh không phải uint8 hoặc phương sai âm.
    """
    if img.dtype != np.uint8:
        raise ValueError("Ảnh đầu vào phải có kiểu np.uint8.")
    if var < 0:
        raise ValueError("Phương sai nhiễu Gaussian không được âm.")

    sigma = np.sqrt(var)
    noise = np.random.normal(0.0, sigma, img.shape)
    noisy_image = img.astype(np.float64) + noise
    return np.clip(noisy_image, 0, 255).astype(np.uint8)


def crop_attack(img: np.ndarray, crop_percent: float = 0.2) -> np.ndarray:
    """Đặt đen vùng góc trên trái để mô phỏng tấn công che khuất.

    Args:
        img: Ảnh đầu vào dạng uint8, có thể là ảnh xám hoặc ảnh màu BGR.
        crop_percent: Tỷ lệ mỗi chiều cần che, từ 0 đến 1. Kích thước ảnh giữ nguyên.

    Returns:
        Bản sao ảnh uint8 có vùng chữ nhật ở góc trên bên trái được đặt thành 0.

    Raises:
        ValueError: Khi ảnh không phải uint8 hoặc tỷ lệ cắt ngoài khoảng 0–1.
    """
    if img.dtype != np.uint8:
        raise ValueError("Ảnh đầu vào phải có kiểu np.uint8.")
    if not 0.0 <= crop_percent <= 1.0:
        raise ValueError("Tỷ lệ cắt phải nằm trong khoảng từ 0 đến 1.")

    attacked = img.copy()
    height, width = attacked.shape[:2]
    crop_h = int(height * crop_percent)
    crop_w = int(width * crop_percent)
    attacked[:crop_h, :crop_w] = 0
    return np.clip(attacked, 0, 255).astype(np.uint8)
