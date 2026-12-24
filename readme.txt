DỰ ÁN: NGHIÊN CỨU VÀ PHÁT TRIỂN MÔ HÌNH THỦY VÂN SỐ SỬ DỤNG BIẾN ĐỔI MIỀN TẦN SỐ DCT NHẰM BẢO VỆ BẢN QUYỀN 
===============================================================

MÔ TẢ PHƯƠNG PHÁP
-----------------
DCT là phép biến đổi cốt lõi để nhúng và trích xuất thủy vân: mỗi bit được
mã hóa bằng quan hệ giữa hai hệ số DCT trong các khối ảnh. DWT được dùng để
chọn băng tần HL làm vùng nhúng; Arnold xáo trộn thủy vân trước khi nhúng và
khôi phục lại sau khi trích xuất.

CẤU TRÚC THƯ MỤC
-----------------
source_code/
   Source/
      app.py
      main_experiments.py
      requirements.txt
      data/
         cover.png
         watermark.png
      src/
         arnold.py
         attacks.py
         dwt_dct_core.py
         metrics.py
      output/
         (các tệp kết quả được tạo khi chạy chương trình)
   readme.txt

YÊU CẦU
-------
- Python 3.12, khuyến nghị bản 64-bit.
- Các thư viện Python được liệt kê trong requirements.txt.
- Ảnh demo được đặt trong data/cover.png và data/watermark.png.

CÀI ĐẶT TRÊN WINDOWS
--------------------
1. Cài Python 3.12. Khi cài, bật tùy chọn thêm Python vào PATH.
2. Mở thư mục dự án trong VS Code.
3. Chọn Terminal > New Terminal. Đảm bảo terminal đang ở thư mục dự án.
4. Tạo môi trường Python riêng:
   python -m venv .venv
5. Cài thư viện của dự án:
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt

CHẠY TOÀN BỘ THỰC NGHIỆM
-------------------------
Trong terminal đang ở thư mục dự án, chạy:
   .\.venv\Scripts\python.exe main_experiments.py

Chương trình đọc data/cover.png và data/watermark.png, sau đó tạo các kết quả
trong output/:
   watermarked.png
   exp1_delta_vs_psnr.png
   exp2_jpeg_vs_nc.png
   exp3_noise_vs_nc.png
   exp4_corner_occlusion_vs_nc.png
   exp5_secret_key_vs_nc.png
   experiment_results.csv
   analysis_vi.md

Chương trình tự tạo output/ nếu thư mục chưa tồn tại.

CHẠY GIAO DIỆN STREAMLIT
------------------------
Trong terminal tại thư mục dự án, chạy:
   .\.venv\Scripts\python.exe -m streamlit run app.py

Mở địa chỉ sau trong trình duyệt:
   http://127.0.0.1:8501

Để dừng Streamlit, nhấn Ctrl+C trong terminal đang chạy.

THỨ TỰ DEMO
-----------
1. Cài Python và thư viện theo hướng dẫn trên.
2. Chạy main_experiments.py để tạo lại kết quả thực nghiệm.
3. Chạy Streamlit bằng app.py để mở giao diện.
4. Trong tab "Đóng Dấu Bản Quyền", chọn dùng ảnh có sẵn hoặc tải ảnh lên,
   sau đó nhấn "Nhúng thủy vân".
5. Chuyển sang tab "Trích Xuất & Xác Thực" để trích xuất và kiểm tra thủy vân.
6. Chuyển sang tab "Giả Lập Tấn Công" để thử các phép tấn công trên ảnh đã nhúng.

LƯU Ý
-----
- Chạy main_experiments.py từ thư mục dự án để chương trình tìm đúng data/
  và lưu kết quả vào output/.
- Giao diện mặc định sử dụng data/cover.png và data/watermark.png; có thể chọn
  tải ảnh từ máy tính thay cho dữ liệu có sẵn.
- Mỗi lần chạy thực nghiệm, các tệp kết quả trong output/ có thể được tạo lại.
- Nếu lệnh python không được nhận diện, hãy cài Python 3.12, thêm Python vào
  PATH rồi mở lại VS Code.
