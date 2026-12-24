"""Lõi nhúng và trích xuất thủy vân bằng DWT kết hợp DCT."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import pywt


def _luminance_channel(image: np.ndarray) -> Tuple[np.ndarray, bool, np.ndarray]:
    """Tạo kênh độ sáng float32 và giữ thông tin để tái tạo ảnh.

    Args:
        image: Ảnh uint8 dạng xám hoặc ảnh màu BGR.

    Returns:
        Bộ ba gồm kênh độ sáng float32, cờ ảnh màu và ảnh YCrCb nếu có.

    Raises:
        ValueError: Khi ảnh không phải ảnh xám hoặc ảnh BGR uint8.
    """
    if image.dtype != np.uint8:
        raise ValueError("Ảnh đầu vào phải có kiểu np.uint8.")
    if image.ndim == 2:
        return image.astype(np.float32), False, np.empty((0,), dtype=np.uint8)
    if image.ndim == 3 and image.shape[2] == 3:
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        luminance = ycrcb[:, :, 0].astype(np.float32)
        return luminance, True, ycrcb
    raise ValueError("Ảnh đầu vào phải là ảnh xám hoặc ảnh màu BGR có 3 kênh.")


def embed_dwt_dct(
    cover_img: np.ndarray,
    watermark_bits: np.ndarray,
    delta: float = 30.0,
) -> np.ndarray:
    """Nhúng chuỗi bit thủy vân vào các khối DCT của băng con HL.

    Args:
        cover_img: Ảnh bìa uint8 dạng xám hoặc màu BGR.
        watermark_bits: Các bit thủy vân, có thể ở dạng 0/1 hoặc 0/255.
        delta: Độ lớn chênh lệch hệ số DCT dùng để mã hóa bit.

    Returns:
        Ảnh uint8 đã nhúng thủy vân, cùng kích thước và số kênh với ảnh bìa.

    Raises:
        ValueError: Khi ảnh không hợp lệ, delta âm hoặc thủy vân vượt sức chứa.
    """
    if delta < 0:
        raise ValueError("delta phải không âm.")
    luminance, is_color, ycrcb = _luminance_channel(cover_img)
    bits = (np.asarray(watermark_bits).reshape(-1) > 0).astype(np.uint8)

    ll, (lh, hl, hh) = pywt.dwt2(luminance.astype(np.float32), "haar")
    watermarked_hl = hl.astype(np.float32, copy=True)
    max_bits = (watermarked_hl.shape[0] // 4) * (watermarked_hl.shape[1] // 4)
    if bits.size > max_bits:
        raise ValueError(
            f"Thủy vân có {bits.size} bit nhưng ảnh chỉ chứa tối đa "
            f"{max_bits} bit. Hãy dùng ảnh bìa lớn hơn hoặc thủy vân nhỏ hơn."
        )

    bit_index = 0
    for row in range(0, watermarked_hl.shape[0] - 3, 4):
        for column in range(0, watermarked_hl.shape[1] - 3, 4):
            if bit_index >= bits.size:
                break
            block = watermarked_hl[row : row + 4, column : column + 4].astype(
                np.float32, copy=True
            )
            dct_block = cv2.dct(block)
            c1 = float(dct_block[1, 2])
            c2 = float(dct_block[2, 1])
            diff = c1 - c2

            if bits[bit_index] == 1:
                if diff <= delta:
                    adjust = (delta - diff + 0.1) / 2.0
                    c1 += adjust
                    c2 -= adjust
            elif diff >= -delta:
                adjust = (diff + delta + 0.1) / 2.0
                c1 -= adjust
                c2 += adjust

            dct_block[1, 2] = np.float32(c1)
            dct_block[2, 1] = np.float32(c2)
            watermarked_hl[row : row + 4, column : column + 4] = cv2.idct(
                dct_block.astype(np.float32)
            )
            bit_index += 1
        if bit_index >= bits.size:
            break

    reconstructed = pywt.idwt2(
        (ll.astype(np.float32), (lh.astype(np.float32), watermarked_hl, hh.astype(np.float32))),
        "haar",
    )
    height, width = luminance.shape
    luminance_uint8 = np.clip(reconstructed[:height, :width], 0, 255).astype(
        np.uint8
    )

    if is_color:
        ycrcb[:, :, 0] = luminance_uint8
        result = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    else:
        result = luminance_uint8
    return np.clip(result, 0, 255).astype(np.uint8)


def extract_dwt_dct(
    watermarked_img: np.ndarray,
    watermark_shape: Tuple[int, int],
) -> np.ndarray:
    """Trích xuất chuỗi bit thủy vân từ ảnh đã nhúng.

    Args:
        watermarked_img: Ảnh uint8 dạng xám hoặc ảnh màu BGR đã nhúng.
        watermark_shape: Chiều cao và chiều rộng của thủy vân ban đầu.

    Returns:
        Mảng phẳng np.uint8 gồm các bit được trích xuất theo thứ tự nhúng.

    Raises:
        ValueError: Khi hình dạng không hợp lệ hoặc ảnh không đủ sức chứa bit.
    """
    if len(watermark_shape) != 2 or watermark_shape[0] <= 0 or watermark_shape[1] <= 0:
        raise ValueError("watermark_shape phải gồm chiều cao và chiều rộng dương.")
    luminance, _, _ = _luminance_channel(watermarked_img)
    _, (_, hl, _) = pywt.dwt2(luminance.astype(np.float32), "haar")
    required_bits = int(watermark_shape[0]) * int(watermark_shape[1])
    max_bits = (hl.shape[0] // 4) * (hl.shape[1] // 4)
    if required_bits > max_bits:
        raise ValueError(
            f"Cần trích {required_bits} bit nhưng ảnh chỉ chứa tối đa {max_bits} bit."
        )

    extracted = np.empty(required_bits, dtype=np.uint8)
    bit_index = 0
    for row in range(0, hl.shape[0] - 3, 4):
        for column in range(0, hl.shape[1] - 3, 4):
            if bit_index >= required_bits:
                break
            block = hl[row : row + 4, column : column + 4].astype(
                np.float32, copy=True
            )
            dct_block = cv2.dct(block)
            extracted[bit_index] = np.uint8(
                1 if dct_block[1, 2] >= dct_block[2, 1] else 0
            )
            bit_index += 1
        if bit_index >= required_bits:
            break
    return extracted
