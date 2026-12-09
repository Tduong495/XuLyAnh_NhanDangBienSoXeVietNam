# XLA_BienSo — Bước 1: tiền xử lý ảnh

Dự án học tập cho **đề tài 14 — Nhận dạng biển số xe Việt Nam**.

**Phiên bản này chỉ là BƯỚC 1:** mở ảnh hoặc camera, xử lý và lưu kết quả. **Chưa định vị, tách hay nhận dạng ký tự biển số.** Không được đưa kết quả hiện tại vào báo cáo như một kết quả nhận dạng hoàn chỉnh.

## 1. Cài đặt trên Windows (Visual Studio Code)

1. Giải nén ZIP vào vị trí tùy chọn, ví dụ `D:\XLA_BienSo_Buoc1`.
2. Mở **VS Code → File → Open Folder** → chọn thư mục đã giải nén.
3. Chọn **Terminal → New Terminal**.
4. Chạy lần lượt (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check_algorithms.py
```

Nếu lệnh `py -3.12` không tồn tại nhưng đã có Python 3.10+, thay bằng `py -3 -m venv .venv` hoặc `python -m venv .venv`.

Không cần kích hoạt môi trường ảo, nên tránh được lỗi PowerShell Execution Policy.

## 2. Chạy ảnh giả lập để kiểm tra

```powershell
.\.venv\Scripts\python.exe create_sample.py
.\.venv\Scripts\python.exe main.py --image data/images/anh_gia_lap.png
```

Ảnh giả lập chỉ dùng kiểm tra chương trình, **không** dùng tính độ chính xác hay thay cho dữ liệu tự chụp của đề tài.

## 3. Thử ảnh thật của bạn

Chạy:

```powershell
.\.venv\Scripts\python.exe main.py
```

Chọn một ảnh `JPG/PNG` có xe và biển số trên máy. Chương trình sẽ hiện 6 ảnh trung gian và lưu vào `results/<thoi_gian>/`.

## 4. Thử camera (webcam hoặc iPhone qua Camo Studio)

```powershell
.\.venv\Scripts\python.exe main.py --camera 0
```

Nếu không mở được camera đúng thiết bị, thử `--camera 1` rồi `--camera 2`. Trên cửa sổ camera: **S** = chụp và xử lý 1 khung hình; **Q** hoặc **Esc** = thoát. Đảm bảo Camo Studio đang phát video trên máy tính nếu sử dụng iPhone.

## 5. Các đầu ra

- `01_anh_goc.png`: ảnh màu ban đầu
- `02_anh_xam.png`: ảnh xám
- `03_loc_nhieu.png`: làm trơn Gaussian
- `04_bien_doc_numpy.png`: biên dọc Sobel **tự cài đặt NumPy**
- `05_top_hat_numpy.png`: phép top-hat **tự cài đặt NumPy**
- `06_closing_numpy.png`: phép closing **tự cài đặt NumPy**
- `00_tong_hop.png`: ảnh ghép để kiểm tra quá trình xử lý

File `check_algorithms.py` so sánh các phép toán tự cài đặt với OpenCV trên ảnh kiểm thử, in `sai so max`, `MSE`.

## 6. Kết quả học được ở bước 1

- Hình dung tác dụng từng bước tiền xử lý.
- Thực hành thuật toán NumPy, thay vì chỉ dùng OpenCV.
- Có ảnh trung gian làm tư liệu **sau khi kiểm chứng thực tế**.

**Bước 2 tiếp theo:** tự động tìm và khoanh biển số bằng ứng viên contour, bộ lọc kích thước/tỉ lệ, sau đó cắt biển số để chuẩn bị tách ký tự.
