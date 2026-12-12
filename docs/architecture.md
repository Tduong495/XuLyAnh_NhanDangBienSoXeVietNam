# Kiến trúc hệ thống và luồng xử lý

## Kiến trúc tổng thể

Trình duyệt gửi ảnh hoặc video tới FastAPI chạy trên máy người dùng. API, CLI và bộ thực nghiệm sử dụng cùng hàm `analyze` trong `src/pipeline.py`. Nhờ vậy, thay đổi thuật toán có thể được kiểm tra bằng dữ liệu gán nhãn trước khi trình diễn trên giao diện.

```mermaid
flowchart LR
    User["Người dùng"] --> Web["Giao diện HTML, CSS và JavaScript"]
    Web -->|"Ảnh, video hoặc nguồn cục bộ"| API["FastAPI · app.py"]
    CLI["Ảnh hoặc camera · main.py"] --> Core["Phân tích ảnh · src/pipeline.py"]
    API -->|"Một ảnh hoặc khung hình lấy mẫu"| Core
    Eval["Ảnh và nhãn · evaluate.py"] --> Core
    Core --> Detect["Định vị · detection.py và preprocessing.py"]
    Core --> Rotate["Hiệu chỉnh · deskew.py"]
    Core --> OCR["Tách và đọc · segmentation.py và recognition.py"]
    OCR --> Model["Ngân hàng mẫu ký tự"]
    API -->|"JSON và đường dẫn ảnh, video"| Web
    API --> Outputs["Đầu ra cục bộ · outputs/"]
    CLI --> Results["Ảnh trung gian · results/"]
    Eval --> Metrics["Chỉ số và CSV · results/"]
```

| Thành phần | Chức năng |
|---|---|
| `frontend/` | Chọn nguồn, phương pháp, bước lấy mẫu video và hiển thị kết quả. |
| `app.py` | Kiểm tra yêu cầu, giải mã ảnh/video, gọi thuật toán và trả dữ liệu cho giao diện. |
| `src/` | Định vị, hiệu chỉnh nghiêng, tách hàng và ký tự, nhận dạng và kiểm tra cú pháp. |
| `models/ocr_glyphs.npz` | Ngân hàng mẫu ký tự lấy từ tập huấn luyện công khai. Chương trình kết hợp mẫu này với ký tự sinh từ font OpenCV. |
| `main.py` | Chạy trực tiếp từ dòng lệnh và lưu hình ảnh trung gian phục vụ kiểm tra. |
| `evaluate*.py` | Tái chạy các phép đo định vị, OCR trên ảnh cắt sẵn và nhận dạng toàn luồng. |

## Sơ đồ xử lý ảnh

```mermaid
flowchart TD
    In["Ảnh BGR hoặc khung hình video"] --> Pre["Ảnh xám, lọc nhiễu, Sobel Gx và top-hat"]
    Pre --> Box["Otsu, closing đa kích thước, tìm và xếp hạng hộp"]
    Box --> Found{"Có hộp ứng viên?"}
    Found -->|"Không"| Empty["Trả danh sách rỗng"]
    Found -->|"Có"| Crop["Cắt theo tọa độ ảnh gốc, ước lượng và sửa nghiêng bằng Hough"]
    Crop --> Method{"Phương pháp nhận dạng"}
    Method -->|"So khớp mẫu hoặc HOG + k-NN"| Segment["Nhị phân và chiếu histogram để tách dòng, ký tự"]
    Segment --> Match["Chuẩn hóa và phân loại từng ký tự"]
    Method -->|"Tesseract"| Tess["Đọc vùng biển cắt bằng Tesseract"]
    Match --> Syntax["Ghép chuỗi và kiểm tra cú pháp"]
    Tess --> Syntax
    Syntax --> Rank["Ưu tiên ứng viên có cú pháp phù hợp và loại hộp trùng"]
    Rank --> Out["Hộp, ảnh cắt, ký tự, góc ước lượng và trạng thái cú pháp"]
```

Bộ định vị dùng nhiều kích thước kernel để giữ nét của biển ở xa và nối các cụm nét. Hộp được xếp hạng bằng mật độ biên, hình dạng và dấu hiệu hàng ký tự. Ảnh cắt được xoay theo góc suy ra từ các đoạn thẳng gần phương ngang. Bản thân phép xoay trong mặt phẳng chỉ hiệu chỉnh độ nghiêng kiểu quay. Góc nhìn chéo mạnh vẫn có thể làm thay đổi hình học của từng ký tự.

Với video, máy chủ đọc tuần tự và xử lý mỗi khung hình thứ `frame_stride`. Dữ liệu trả về có số thứ tự khung hình và thời điểm. Các bản ghi là kết quả theo từng khung hình lấy mẫu. Một xe có thể xuất hiện trong nhiều bản ghi. Chế độ xuất video ghi các khung hình đã lấy mẫu ra tệp AVI đã đánh dấu.

## Giao diện với máy chủ

| Yêu cầu | Công việc | Dữ liệu trả về |
|---|---|---|
| `GET /api/health` | Kiểm tra trạng thái máy chủ và Tesseract. | Phương pháp sẵn có và trạng thái Tesseract. |
| `POST /api/process_image` | Nhận một tệp ảnh và phương pháp OCR. Giới hạn 20 MiB. | Ảnh khoanh vùng, các chuỗi nhận dạng và ảnh cắt. |
| `POST /api/process` | Nhận video tải lên, phương pháp và bước lấy mẫu. Giới hạn 250 MiB. | Số khung hình, thời gian xử lý, kết quả theo khung hình và tệp AVI nếu bật xuất video. |
| `POST /api/process_local` | Đọc video tại `uploads/12.mp4` hoặc theo biến môi trường `ALPR_DEFAULT_VIDEO`. | Cùng định dạng với xử lý video tải lên. |
| `GET /outputs/...` | Cung cấp tệp kết quả đã sinh. | Ảnh hoặc video tương ứng. |

Mỗi lượt xử lý có thư mục đầu ra riêng. Video tải lên được xóa khỏi thư mục tải tạm sau khi xử lý. Khi chia sẻ ảnh hoặc video kết quả, chỉ dùng tệp được phép công bố. Các thư mục `data/private/`, `uploads/` và `outputs/` được loại khỏi Git.

## Trình diễn và bàn giao

1. Từ thư mục dự án trên Windows, chạy `run_first_time.bat` ở lần đầu hoặc `run.bat` nếu đã cài thư viện và mở `http://127.0.0.1:8000`.
2. Dùng `data/images/anh_gia_lap.png` với HOG + k-NN. Kết quả chờ đợi là `30F12345` cùng ảnh khoanh biển và ảnh cắt. Đây là ảnh giả lập để xác nhận các thành phần kết nối đúng.
3. Tải video ngắn được phép sử dụng. Kiểm tra thời điểm của kết quả, thử thay bước lấy mẫu và tải video đã đánh dấu nếu bật tùy chọn đó.
4. Chạy lệnh sau để minh họa các bước trung gian trong thư mục `results/`.

```powershell
.\.venv\Scripts\python.exe main.py --image data/images/anh_gia_lap.png --no-display
```

5. Thực hiện các lệnh kiểm thử trong [README](../README.md). Đối chiếu bảng kết quả ảnh công khai và dữ liệu tự chụp trong [bản nháp báo cáo](report.md) trước khi bảo vệ.
