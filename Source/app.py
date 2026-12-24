"""Giao diện Streamlit để nhúng, trích xuất và kiểm tra độ bền thủy vân."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.arnold import arnold_transform, inverse_arnold_transform
from src.attacks import crop_attack, gaussian_noise, jpeg_compression
from src.dwt_dct_core import embed_dwt_dct, extract_dwt_dct
from src.metrics import calculate_nc


st.set_page_config(
    page_title="Hệ Thống Thủy Vân Số DWT-DCT & Arnold",
    layout="wide",
)


def _decode_uploaded_file(uploaded_file: Any, grayscale: bool = False) -> Optional[np.ndarray]:
    """Giải mã tệp tải lên thành ảnh OpenCV.

    Args:
        uploaded_file: Đối tượng tệp do Streamlit cung cấp.
        grayscale: Chọn giải mã ảnh xám nếu giá trị là True.

    Returns:
        Ảnh đã giải mã hoặc None nếu chưa tải tệp hay tệp không hợp lệ.
    """
    if uploaded_file is None:
        return None
    raw_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    return cv2.imdecode(raw_bytes, mode)


def _read_demo_image(filename: str, grayscale: bool = False) -> Optional[np.ndarray]:
    """Đọc một ảnh demo trong thư mục data.

    Args:
        filename: Tên tệp ảnh nằm trong thư mục data.
        grayscale: Chọn đọc ảnh xám nếu giá trị là True.

    Returns:
        Ảnh đã đọc hoặc None nếu tệp không tồn tại hay không giải mã được.
    """
    path = BASE_DIR / "data" / filename
    mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    return cv2.imread(str(path), mode)


def _prepare_watermark(image: np.ndarray) -> np.ndarray:
    """Chuẩn hóa logo về ma trận nhị phân 64 × 64.

    Args:
        image: Ảnh logo đầu vào, dạng xám hoặc màu BGR.

    Returns:
        Thủy vân uint8 có giá trị 0 hoặc 1, kích thước 64 × 64.
    """
    if image.ndim == 3:
        grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        grayscale = image
    resized = cv2.resize(grayscale, (64, 64), interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(resized, 128, 255, cv2.THRESH_BINARY)
    return (binary // 255).astype(np.uint8)


def _restore_watermark(
    image: np.ndarray,
    watermark_shape: Tuple[int, int],
    secret_key: int,
) -> np.ndarray:
    """Trích xuất thủy vân từ ảnh rồi giải mã Arnold.

    Args:
        image: Ảnh uint8 đã nhúng thủy vân.
        watermark_shape: Kích thước ma trận thủy vân.
        secret_key: Số vòng biến đổi Arnold đã dùng khi nhúng.

    Returns:
        Logo khôi phục dạng uint8, có giá trị 0 hoặc 255.
    """
    scrambled_bits = extract_dwt_dct(image, watermark_shape)
    scrambled_image = scrambled_bits.reshape(watermark_shape)
    restored_bits = inverse_arnold_transform(scrambled_image, secret_key)
    return (restored_bits * np.uint8(255)).astype(np.uint8)


def _to_rgb(image: np.ndarray) -> np.ndarray:
    """Chuyển ảnh BGR sang RGB để Streamlit hiển thị đúng màu.

    Args:
        image: Ảnh xám hoặc ảnh màu BGR.

    Returns:
        Ảnh RGB nếu đầu vào có ba kênh, nếu không trả về ảnh xám.
    """
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def _render_attack_column(
    column: Any,
    label: str,
    key_suffix: str,
    attack: Callable[[np.ndarray], np.ndarray],
) -> None:
    """Hiển thị và chạy một phép tấn công trong một cột giao diện.

    Args:
        column: Cột Streamlit sẽ chứa các thành phần giao diện.
        label: Nhãn nút chạy phép tấn công.
        key_suffix: Hậu tố duy nhất cho khóa nút Streamlit.
        attack: Hàm nhận ảnh uint8 và trả ảnh uint8 sau tấn công.
    """
    with column:
        st.subheader(label)
        if st.button(f"Chạy {label}", key=f"attack_{key_suffix}"):
            watermarked = st.session_state.get("watermarked_img")
            watermark_shape = st.session_state.get("wm_shape")
            if watermarked is None or watermark_shape is None:
                st.warning("Hãy nhúng thủy vân ở Tab 1 trước khi chạy tấn công.")
                return
            try:
                with st.spinner(f"Đang mô phỏng {label.lower()}..."):
                    attacked = attack(watermarked)
                    secret_key = int(st.session_state.get("secret_key", 15))
                    restored = _restore_watermark(
                        attacked, tuple(watermark_shape), secret_key
                    )
                st.image(_to_rgb(attacked), caption="Ảnh sau tấn công", use_container_width=True)
                st.image(restored, caption="Thủy vân trích xuất", width=220)
                original = st.session_state.get("original_wm")
                if original is not None:
                    nc = calculate_nc(original, restored // 255)
                    st.metric("NC", f"{nc:.4f}")
            except Exception as error:
                st.error(f"Không thể hoàn thành phép tấn công: {error}")


def main() -> None:
    """Khởi tạo trạng thái và dựng ba tab của ứng dụng Streamlit.

    Returns:
        None.
    """
    defaults = {
        "watermarked_img": None,
        "original_wm": None,
        "wm_shape": (64, 64),
        "secret_key": 15,
    }
    for state_key, default_value in defaults.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = default_value

    st.title("Thủy vân số ẩn đa miền DWT-DCT kết hợp mã hóa Arnold")
    st.caption(
        "Nhúng logo nhị phân trong miền tần số, xáo trộn logo bằng Arnold và "
        "đánh giá khả năng khôi phục sau các phép tấn công ảnh."
    )
    embed_tab, extract_tab, attack_tab = st.tabs(
        ["1. Đóng Dấu Bản Quyền", "2. Trích Xuất & Xác Thực", "3. Giả Lập Tấn Công"]
    )

    with embed_tab:
        st.subheader("Nhúng thủy vân vào ảnh bìa")
        source = st.radio(
            "Nguồn dữ liệu:",
            [
                "Tải ảnh lên từ máy",
                "Dùng dữ liệu có sẵn (data/cover.png & watermark.png)",
            ],
            index=1,
            key="embed_data_source",
        )
        upload_cover = None
        upload_watermark = None
        if source == "Tải ảnh lên từ máy":
            upload_columns = st.columns(2)
            with upload_columns[0]:
                upload_cover = st.file_uploader(
                    "Ảnh bìa (PNG/JPG)",
                    type=["png", "jpg", "jpeg"],
                    key="cover_upload",
                )
            with upload_columns[1]:
                upload_watermark = st.file_uploader(
                    "Logo thủy vân (PNG/JPG)",
                    type=["png", "jpg", "jpeg"],
                    key="watermark_upload",
                )

        secret_key = int(
            st.number_input(
                "Secret Key (số vòng Arnold)",
                min_value=0,
                max_value=10000,
                value=15,
                step=1,
                key="embed_secret_key_input",
            )
        )
        delta = float(
            st.slider(
                "Cường độ nhúng delta",
                min_value=10.0,
                max_value=100.0,
                value=30.0,
                step=5.0,
                key="embed_delta",
            )
        )

        if st.button("Nhúng thủy vân", type="primary", key="embed_button"):
            try:
                with st.spinner("Đang chuẩn hóa logo và nhúng thủy vân..."):
                    if source == "Tải ảnh lên từ máy":
                        cover = _decode_uploaded_file(upload_cover)
                        watermark_image = _decode_uploaded_file(upload_watermark)
                    else:
                        cover = _read_demo_image("cover.png")
                        watermark_image = _read_demo_image("watermark.png")
                    if cover is None:
                        raise ValueError(
                            "Không đọc được ảnh bìa. Hãy tải ảnh lên hoặc đặt "
                            "data/cover.png vào thư mục dự án."
                        )
                    if watermark_image is None:
                        raise ValueError(
                            "Không đọc được logo. Hãy tải ảnh lên hoặc đặt "
                            "data/watermark.png vào thư mục dự án."
                        )

                    original_watermark = _prepare_watermark(watermark_image)
                    scrambled_watermark = arnold_transform(
                        original_watermark, secret_key
                    )
                    marked_image = embed_dwt_dct(
                        cover,
                        scrambled_watermark.reshape(-1),
                        delta=delta,
                    )
                    output_directory = BASE_DIR / "output"
                    output_directory.mkdir(parents=True, exist_ok=True)
                    output_image_path = output_directory / "watermarked.png"
                    image_saved = cv2.imwrite(
                        str(output_image_path),
                        np.clip(marked_image, 0, 255).astype(np.uint8),
                    )
                    if not image_saved:
                        raise OSError(
                            f"Không thể lưu ảnh thủy vân tại {output_image_path}."
                        )
                st.session_state["watermarked_img"] = np.clip(
                    marked_image, 0, 255
                ).astype(np.uint8)
                st.session_state["original_wm"] = original_watermark
                st.session_state["wm_shape"] = original_watermark.shape
                st.session_state["secret_key"] = secret_key
                st.success(
                    "Đã nhúng thủy vân thành công. Ảnh đã lưu tại output/watermarked.png."
                )
            except Exception as error:
                st.error(f"Không thể nhúng thủy vân: {error}")

        marked_image = st.session_state.get("watermarked_img")
        if marked_image is not None:
            st.image(
                _to_rgb(marked_image),
                caption="Ảnh đã nhúng thủy vân",
                use_container_width=True,
            )
            encoded_success, encoded_png = cv2.imencode(".png", marked_image)
            if encoded_success:
                st.download_button(
                    "Tải ảnh đã nhúng (.png)",
                    data=encoded_png.tobytes(),
                    file_name="watermarked.png",
                    mime="image/png",
                    key="download_watermarked",
                )

    with extract_tab:
        st.subheader("Trích xuất thủy vân và xác thực khóa")
        stored_image = st.session_state.get("watermarked_img")
        extraction_source = st.radio(
            "Ảnh cần kiểm tra:",
            ["Ảnh đã nhúng trong phiên", "Tải ảnh đã nhúng lên"],
            index=0 if stored_image is not None else 1,
            key="extraction_source",
        )
        uploaded_marked = None
        if extraction_source == "Tải ảnh đã nhúng lên":
            uploaded_marked = st.file_uploader(
                "Chọn ảnh đã nhúng thủy vân",
                type=["png", "jpg", "jpeg"],
                key="extraction_upload",
            )

        stored_shape = tuple(st.session_state.get("wm_shape", (64, 64)))
        shape_columns = st.columns(2)
        with shape_columns[0]:
            watermark_height = int(
                st.number_input(
                    "Chiều cao thủy vân",
                    min_value=1,
                    max_value=1024,
                    value=int(stored_shape[0]),
                    step=1,
                    key="extract_watermark_height",
                    disabled=extraction_source == "Ảnh đã nhúng trong phiên",
                )
            )
        with shape_columns[1]:
            watermark_width = int(
                st.number_input(
                    "Chiều rộng thủy vân",
                    min_value=1,
                    max_value=1024,
                    value=int(stored_shape[1]),
                    step=1,
                    key="extract_watermark_width",
                    disabled=extraction_source == "Ảnh đã nhúng trong phiên",
                )
            )
        secret_key = int(
            st.number_input(
                "Secret Key",
                min_value=0,
                max_value=10000,
                value=int(st.session_state.get("secret_key", 15)),
                step=1,
                key="extract_secret_key",
            )
        )

        if st.button("Trích xuất thủy vân", type="primary", key="extract_button"):
            try:
                if extraction_source == "Ảnh đã nhúng trong phiên":
                    image_to_extract = stored_image
                    extraction_shape = stored_shape
                    if image_to_extract is None:
                        raise ValueError("Chưa có ảnh trong phiên. Hãy tải ảnh lên.")
                else:
                    image_to_extract = _decode_uploaded_file(uploaded_marked)
                    extraction_shape = (watermark_height, watermark_width)
                    if image_to_extract is None:
                        raise ValueError("Hãy tải lên một ảnh đã nhúng hợp lệ.")
                with st.spinner("Đang trích xuất và giải mã Arnold..."):
                    restored = _restore_watermark(
                        image_to_extract, extraction_shape, secret_key
                    )
                st.image(restored, caption="Thủy vân đã khôi phục", width=280)
                original_watermark = st.session_state.get("original_wm")
                if (
                    original_watermark is not None
                    and tuple(original_watermark.shape) == tuple(extraction_shape)
                ):
                    nc = calculate_nc(original_watermark, restored // 255)
                    st.metric("NC so với thủy vân gốc", f"{nc:.4f}")
                else:
                    st.info("Không có thủy vân gốc trong phiên để tính chỉ số NC.")
            except Exception as error:
                st.error(f"Không thể trích xuất thủy vân: {error}")

    with attack_tab:
        st.subheader("Đánh giá độ bền trước các phép tấn công")
        st.caption("Mỗi phép tấn công chạy độc lập trên ảnh đã nhúng trong phiên.")
        attack_columns = st.columns(3)
        _render_attack_column(
            attack_columns[0], "Nén JPEG Q=30", "jpeg", jpeg_compression
        )
        _render_attack_column(
            attack_columns[1], "Nhiễu Gaussian var=200", "gaussian", gaussian_noise
        )
        _render_attack_column(
            attack_columns[2], "Che vùng góc trên trái 20%", "crop", crop_attack
        )


if __name__ == "__main__":
    main()
