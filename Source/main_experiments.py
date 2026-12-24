"""Chạy các thực nghiệm định lượng cho phương pháp DWT-DCT và Arnold."""

from __future__ import annotations

import os
import sys
import csv
from typing import List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.arnold import arnold_transform, inverse_arnold_transform
from src.attacks import crop_attack, gaussian_noise, jpeg_compression
from src.dwt_dct_core import embed_dwt_dct, extract_dwt_dct
from src.metrics import calculate_nc, calculate_psnr


def _configure_console_encoding() -> None:
    """Cấu hình UTF-8 cho thông báo tiếng Việt trên console nếu khả dụng.

    Returns:
        None.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _load_experiment_images() -> Tuple[np.ndarray, np.ndarray]:
    """Đọc ảnh bìa và logo demo từ thư mục data.

    Returns:
        Ảnh bìa BGR và logo nhị phân uint8 có kích thước 64 × 64.

    Raises:
        FileNotFoundError: Khi thiếu ảnh cover.png hoặc watermark.png.
        ValueError: Khi OpenCV không giải mã được một trong hai ảnh.
    """
    cover_path = os.path.join("data", "cover.png")
    watermark_path = os.path.join("data", "watermark.png")
    if not os.path.exists(cover_path) or not os.path.exists(watermark_path):
        raise FileNotFoundError(
            "Thiếu dữ liệu đầu vào. Hãy đặt ảnh thật tại data/cover.png và "
            "data/watermark.png rồi chạy lại chương trình."
        )

    cover = cv2.imread(cover_path, cv2.IMREAD_COLOR)
    watermark_image = cv2.imread(watermark_path, cv2.IMREAD_GRAYSCALE)
    if cover is None:
        raise ValueError(f"Không thể đọc ảnh bìa: {cover_path}")
    if watermark_image is None:
        raise ValueError(f"Không thể đọc logo: {watermark_path}")

    resized = cv2.resize(
        watermark_image, (64, 64), interpolation=cv2.INTER_AREA
    )
    _, watermark_binary = cv2.threshold(
        resized, 128, 255, cv2.THRESH_BINARY
    )
    return cover, watermark_binary


def _extract_and_restore(
    image: np.ndarray,
    watermark_shape: Tuple[int, int],
    secret_key: int,
) -> np.ndarray:
    """Trích xuất thủy vân từ ảnh và giải mã Arnold.

    Args:
        image: Ảnh uint8 có thể đã qua tấn công.
        watermark_shape: Kích thước thủy vân ban đầu.
        secret_key: Số vòng biến đổi Arnold.

    Returns:
        Thủy vân khôi phục dạng ma trận uint8 0/1.
    """
    bits = extract_dwt_dct(image, watermark_shape)
    scrambled = bits.reshape(watermark_shape)
    return inverse_arnold_transform(scrambled, secret_key).astype(np.uint8)


def _save_curve(
    x_values: np.ndarray,
    y_values: np.ndarray,
    title: str,
    x_label: str,
    y_label: str,
    output_path: str,
    reverse_x: bool = False,
) -> None:
    """Vẽ, định dạng và lưu một đồ thị thực nghiệm.

    Args:
        x_values: Các giá trị trên trục X.
        y_values: Các giá trị tương ứng trên trục Y.
        title: Tiêu đề đồ thị bằng tiếng Việt.
        x_label: Nhãn trục X bằng tiếng Việt.
        y_label: Nhãn trục Y bằng tiếng Việt.
        output_path: Đường dẫn tệp ảnh đầu ra.
        reverse_x: Đảo chiều trục X nếu giá trị là True.

    Returns:
        None.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(x_values, y_values, marker="o", linewidth=2)
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.grid(True)
    if reverse_x:
        plt.gca().invert_xaxis()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _write_experiment_outputs(
    output_dir: str,
    cover: np.ndarray,
    watermark_bits: np.ndarray,
    capacity_bits: int,
    secret_key: int,
    baseline_psnr: float,
    baseline_nc: float,
    delta_values: np.ndarray,
    psnr_values: List[float],
    jpeg_qualities: np.ndarray,
    jpeg_nc_values: List[float],
    noise_variances: np.ndarray,
    noise_nc_values: List[float],
    occlusion_percentages: np.ndarray,
    occlusion_nc_values: List[float],
    tested_keys: np.ndarray,
    key_nc_values: List[float],
) -> None:
    """Lưu số liệu CSV và bản phân tích tiếng Việt cho bộ ảnh đang chạy.

    Args:
        output_dir: Thư mục lưu các kết quả thực nghiệm.
        cover: Ảnh bìa BGR đã dùng trong các phép đo.
        watermark_bits: Logo nhị phân sau khi chuẩn hóa thành 0/1.
        capacity_bits: Sức chứa tính theo số bit của ảnh bìa.
        secret_key: Số vòng Arnold được dùng khi nhúng.
        baseline_psnr: PSNR của ảnh nhúng với delta chuẩn.
        baseline_nc: NC khi trích xuất không có tấn công.
        delta_values: Các mức delta đã khảo sát.
        psnr_values: PSNR tương ứng với từng delta.
        jpeg_qualities: Các mức chất lượng JPEG đã khảo sát.
        jpeg_nc_values: NC tương ứng với từng mức JPEG.
        noise_variances: Các phương sai nhiễu Gaussian đã khảo sát.
        noise_nc_values: NC tương ứng với từng phương sai nhiễu.
        occlusion_percentages: Tỷ lệ mỗi chiều bị che tại góc trên trái.
        occlusion_nc_values: NC tương ứng với từng mức che góc.
        tested_keys: Các số vòng Arnold dùng trong thử nghiệm khóa.
        key_nc_values: NC tương ứng với từng số vòng giải mã.

    Returns:
        None.
    """
    csv_path = os.path.join(output_dir, "experiment_results.csv")
    rows: List[Tuple[str, str, float, str]] = [
        ("baseline", "delta=30", baseline_psnr, "dB"),
        ("baseline", f"decode_iterations={secret_key}", baseline_nc, "NC"),
    ]
    rows.extend(
        ("delta_vs_psnr", f"delta={int(delta)}", float(psnr), "dB")
        for delta, psnr in zip(delta_values, psnr_values)
    )
    rows.extend(
        ("jpeg_quality_vs_nc", f"quality={int(quality)}", float(nc), "NC")
        for quality, nc in zip(jpeg_qualities, jpeg_nc_values)
    )
    rows.extend(
        ("gaussian_variance_vs_nc", f"variance={int(variance)}", float(nc), "NC")
        for variance, nc in zip(noise_variances, noise_nc_values)
    )
    rows.extend(
        (
            "corner_occlusion_vs_nc",
            f"percent_per_side={int(percent)}",
            float(nc),
            "NC",
        )
        for percent, nc in zip(occlusion_percentages, occlusion_nc_values)
    )
    rows.extend(
        ("arnold_key_vs_nc", f"decode_iterations={int(key)}", float(nc), "NC")
        for key, nc in zip(tested_keys, key_nc_values)
    )
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(("experiment", "parameter", "value", "unit"))
        writer.writerows(rows)

    delta_by_value = {
        int(delta): float(psnr) for delta, psnr in zip(delta_values, psnr_values)
    }
    jpeg_by_value = {
        int(quality): float(nc)
        for quality, nc in zip(jpeg_qualities, jpeg_nc_values)
    }
    noise_by_value = {
        int(variance): float(nc)
        for variance, nc in zip(noise_variances, noise_nc_values)
    }
    occlusion_by_value = {
        int(percent): float(nc)
        for percent, nc in zip(occlusion_percentages, occlusion_nc_values)
    }
    key_by_value = {
        int(key): float(nc) for key, nc in zip(tested_keys, key_nc_values)
    }
    wrong_key_scores = [
        score for key, score in key_by_value.items() if key != secret_key
    ]
    highest_wrong_key_nc = max(wrong_key_scores) if wrong_key_scores else float("nan")
    cover_height, cover_width = cover.shape[:2]
    watermark_white_ratio = float(np.mean(watermark_bits))
    masked_area_at_20 = 20 * 20 / 10000

    report_path = os.path.join(output_dir, "analysis_vi.md")
    report_lines = [
        "# Phân tích thực nghiệm trên dữ liệu của dự án",
        "",
        "## Dữ liệu và cấu hình",
        "",
        f"- Ảnh bìa: `data/cover.png`, {cover_width} × {cover_height} px, "
        f"{cover.shape[2] if cover.ndim == 3 else 1} kênh.",
        f"- Logo: `data/watermark.png`, chuẩn hóa về "
        f"{watermark_bits.shape[1]} × {watermark_bits.shape[0]} bit.",
        f"- Payload: {watermark_bits.size} bit; sức chứa ảnh bìa: "
        f"{capacity_bits} bit; tỷ lệ sử dụng: "
        f"{100.0 * watermark_bits.size / max(capacity_bits, 1):.2f}%.",
        f"- Tỷ lệ bit 1 của logo sau nhị phân hóa: {watermark_white_ratio:.4f}.",
        f"- Khóa Arnold: {secret_key} vòng; seed nhiễu: 42; delta cơ sở: 30.",
        "- Logo được chuyển sang ảnh xám, resize bằng INTER_AREA rồi ngưỡng hóa "
        "tại 128; mọi phép đo dùng cùng quy trình này.",
        "",
        "## Kết quả chính",
        "",
        "| Phép đo | Giá trị |",
        "|---|---:|",
        f"| PSNR, ảnh sạch, delta=30 | {baseline_psnr:.4f} dB |",
        f"| NC, trích xuất ảnh sạch | {baseline_nc:.6f} |",
        f"| PSNR tại delta=10 | {delta_by_value.get(10, float('nan')):.4f} dB |",
        f"| PSNR tại delta=100 | {delta_by_value.get(100, float('nan')):.4f} dB |",
        f"| NC sau JPEG Q=30 | {jpeg_by_value.get(30, float('nan')):.6f} |",
        f"| NC sau JPEG Q=80 | {jpeg_by_value.get(80, float('nan')):.6f} |",
        f"| NC sau JPEG Q=100 | {jpeg_by_value.get(100, float('nan')):.6f} |",
        f"| NC sau Gaussian var=200 | {noise_by_value.get(200, float('nan')):.6f} |",
        f"| NC sau Gaussian var=500 | {noise_by_value.get(500, float('nan')):.6f} |",
        f"| NC khi che 20% mỗi chiều ở góc trên trái | "
        f"{occlusion_by_value.get(20, float('nan')):.6f} |",
        f"| NC với khóa đúng ({secret_key}) | "
        f"{key_by_value.get(secret_key, float('nan')):.6f} |",
        f"| NC cao nhất trong các khóa sai đã thử | {highest_wrong_key_nc:.6f} |",
        "",
        "## Diễn giải",
        "",
        f"Trên cặp ảnh này, tăng delta từ 10 lên 100 làm PSNR giảm từ "
        f"{delta_by_value.get(10, float('nan')):.2f} dB xuống "
        f"{delta_by_value.get(100, float('nan')):.2f} dB. Đây là đánh đổi "
        "giữa độ biến dạng nhìn thấy và biên quyết định của bit nhúng; một cặp "
        "ảnh chưa đủ để kết luận đây là mức tối ưu cho ảnh nói chung.",
        f"NC sau JPEG Q=30 là {jpeg_by_value.get(30, float('nan')):.3f}, trong "
        f"khi Q=80 là {jpeg_by_value.get(80, float('nan')):.3f}. Với cấu hình "
        "đang dùng, nén JPEG mạnh làm hỏng nhiều quyết định bit hơn nhiễu Gaussian "
        "var=200 hoặc phép che góc 20%.",
        f"Phép che góc 20% đặt đen một hình chữ nhật có kích thước 20% chiều cao "
        f"và 20% chiều rộng, tức che {masked_area_at_20 * 100:.1f}% tổng số pixel. "
        "Đây là che khuất một vùng, không phải cắt ảnh rồi thay đổi kích thước.",
        "Khóa trong chương trình chỉ là số vòng đảo Arnold. Kết quả thử khóa đo "
        "độ nhạy của bước giải xáo trộn; nó không chứng minh tính an toàn mật mã. "
        "Arnold trên ảnh hữu hạn có chu kỳ, vì vậy không nên mô tả nó như một "
        "mật mã hiện đại. NC của mã là cosine similarity không trừ trung bình; "
        f"do logo có {watermark_white_ratio:.1%} bit 1, NC của khóa sai có thể "
        "dương ngay cả khi mẫu khôi phục không khớp.",
        "",
        "## Giới hạn của phép đo",
        "",
        "- Chỉ dùng một ảnh bìa và một logo; số liệu mô tả đúng cặp dữ liệu này.",
        "- Mỗi mức nhiễu chạy một lần với seed cố định 42. Chưa tính trung bình, "
        "độ lệch chuẩn hoặc khoảng tin cậy qua nhiều lần thử.",
        "- Phép `crop_attack` hiện mô phỏng che vùng ở góc trên trái bằng pixel 0; "
        "không mô phỏng mất đồng bộ do cắt và dịch ảnh.",
        "- Không có mã sửa lỗi hoặc lặp watermark; JPEG Q=30 là điểm yếu đã "
        "quan sát được trong thí nghiệm này.",
        "",
        "Các số liệu đầy đủ nằm trong `experiment_results.csv`; đồ thị được lưu "
        "ở các tệp `exp1_...png` đến `exp5_...png`. Tham khảo thuật toán và "
        "thư viện tại [`REFERENCES.md`](../REFERENCES.md).",
        "",
    ]
    with open(report_path, "w", encoding="utf-8") as report_file:
        report_file.write("\n".join(report_lines))


def main() -> int:
    """Chạy ba khảo sát và lưu biểu đồ vào thư mục output.

    Returns:
        Mã thoát 0 nếu thực nghiệm hoàn tất, 1 nếu thiếu hoặc lỗi dữ liệu.
    """
    _configure_console_encoding()
    try:
        np.random.seed(42)
        cover, watermark_binary = _load_experiment_images()
        os.makedirs("output", exist_ok=True)
        secret_key = 15
        watermark_bits = (watermark_binary // 255).astype(np.uint8)
        scrambled_watermark = arnold_transform(watermark_bits, secret_key)
        watermark_shape = watermark_bits.shape

        delta_values = np.arange(10, 101, 10, dtype=np.int32)
        psnr_values = []
        for delta in delta_values:
            watermarked = embed_dwt_dct(
                cover, scrambled_watermark.reshape(-1), delta=float(delta)
            )
            psnr_values.append(calculate_psnr(cover, watermarked))
        _save_curve(
            delta_values,
            np.asarray(psnr_values, dtype=np.float64),
            "Ảnh hưởng của cường độ nhúng đến chất lượng ảnh",
            "Cường độ nhúng delta",
            "PSNR (dB)",
            os.path.join("output", "exp1_delta_vs_psnr.png"),
        )

        baseline_watermarked = embed_dwt_dct(
            cover, scrambled_watermark.reshape(-1), delta=30.0
        )
        watermarked_image_path = os.path.join("output", "watermarked.png")
        image_saved = cv2.imwrite(
            watermarked_image_path,
            np.clip(baseline_watermarked, 0, 255).astype(np.uint8),
        )
        if not image_saved:
            raise OSError(f"Không thể lưu ảnh thủy vân tại {watermarked_image_path}.")
        print(f"Đã lưu ảnh bìa có thủy vân tại {watermarked_image_path}.")

        jpeg_qualities = np.arange(10, 101, 10, dtype=np.int32)
        jpeg_nc_values = []
        for quality in jpeg_qualities:
            attacked = jpeg_compression(baseline_watermarked, int(quality))
            restored = _extract_and_restore(attacked, watermark_shape, secret_key)
            jpeg_nc_values.append(calculate_nc(watermark_bits, restored))
        _save_curve(
            jpeg_qualities,
            np.asarray(jpeg_nc_values, dtype=np.float64),
            "Độ bền thủy vân trước nén JPEG",
            "Chất lượng nén JPEG (Q)",
            "Hệ số tương quan NC",
            os.path.join("output", "exp2_jpeg_vs_nc.png"),
            reverse_x=True,
        )

        noise_variances = np.arange(50, 501, 50, dtype=np.int32)
        noise_nc_values = []
        for variance in noise_variances:
            attacked = gaussian_noise(baseline_watermarked, float(variance))
            restored = _extract_and_restore(attacked, watermark_shape, secret_key)
            noise_nc_values.append(calculate_nc(watermark_bits, restored))
        _save_curve(
            noise_variances,
            np.asarray(noise_nc_values, dtype=np.float64),
            "Độ bền thủy vân trước nhiễu Gaussian",
            "Phương sai nhiễu Gaussian",
            "Hệ số tương quan NC",
            os.path.join("output", "exp3_noise_vs_nc.png"),
        )

        occlusion_percentages = np.arange(0, 51, 10, dtype=np.int32)
        occlusion_nc_values = []
        for percentage in occlusion_percentages:
            attacked = crop_attack(baseline_watermarked, float(percentage) / 100.0)
            restored = _extract_and_restore(attacked, watermark_shape, secret_key)
            occlusion_nc_values.append(calculate_nc(watermark_bits, restored))
        _save_curve(
            occlusion_percentages,
            np.asarray(occlusion_nc_values, dtype=np.float64),
            "Độ bền khi che vùng góc trên trái",
            "Tỷ lệ mỗi chiều bị che (%)",
            "Hệ số tương quan NC",
            os.path.join("output", "exp4_corner_occlusion_vs_nc.png"),
        )

        tested_keys = np.asarray([0, 1, 5, 10, 14, 15, 16, 20, 30], dtype=np.int32)
        scrambled_bits = extract_dwt_dct(baseline_watermarked, watermark_shape)
        scrambled_image = scrambled_bits.reshape(watermark_shape)
        key_nc_values = []
        for candidate_key in tested_keys:
            restored = inverse_arnold_transform(scrambled_image, int(candidate_key))
            key_nc_values.append(calculate_nc(watermark_bits, restored))
        _save_curve(
            tested_keys,
            np.asarray(key_nc_values, dtype=np.float64),
            "Ảnh hưởng của số vòng Arnold khi khôi phục thủy vân",
            "Số vòng Arnold dùng để giải mã",
            "Hệ số tương quan NC",
            os.path.join("output", "exp5_secret_key_vs_nc.png"),
        )

        capacity_bits = ((cover.shape[0] + 1) // 2 // 4) * (
            (cover.shape[1] + 1) // 2 // 4
        )
        baseline_psnr = calculate_psnr(cover, baseline_watermarked)
        baseline_restored = _extract_and_restore(
            baseline_watermarked, watermark_shape, secret_key
        )
        baseline_nc = calculate_nc(watermark_bits, baseline_restored)
        _write_experiment_outputs(
            output_dir="output",
            cover=cover,
            watermark_bits=watermark_bits,
            capacity_bits=capacity_bits,
            secret_key=secret_key,
            baseline_psnr=baseline_psnr,
            baseline_nc=baseline_nc,
            delta_values=delta_values,
            psnr_values=psnr_values,
            jpeg_qualities=jpeg_qualities,
            jpeg_nc_values=jpeg_nc_values,
            noise_variances=noise_variances,
            noise_nc_values=noise_nc_values,
            occlusion_percentages=occlusion_percentages,
            occlusion_nc_values=occlusion_nc_values,
            tested_keys=tested_keys,
            key_nc_values=key_nc_values,
        )

        print(
            "Đã hoàn thành 5 thực nghiệm. Ảnh thủy vân, đồ thị, CSV và phân tích "
            "được lưu trong thư mục output/."
        )
        return 0
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    except Exception as error:
        print(f"Thực nghiệm không hoàn tất: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
