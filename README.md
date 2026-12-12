# Nhận dạng biển số xe Việt Nam

Dự án đề tài 14. Web FastAPI nhận ảnh, video tải lên hoặc video mẫu cục bộ. Kết quả gồm khung biển số, ảnh cắt, chuỗi ký tự, trạng thái cú pháp và thời điểm trong video. Có thể tải video AVI đã đánh dấu ở nhịp lấy mẫu.

## Tài liệu bàn giao

- [Kiến trúc, sơ đồ pipeline và cách trình diễn](docs/architecture.md)
- [Cơ sở lý thuyết và kiểm chứng bằng OpenCV](docs/theory.md)
- [Tách và nhận dạng ký tự](docs/recognition.md)
- [Ảnh, nhãn và cách tái lập thực nghiệm](docs/data.md)
- [Biểu đồ và ba ca sai trên tập công khai](docs/public_results.md)
- [Bản nháp báo cáo và checklist nộp bài](docs/report.md)
- [Bảng ghi nhận đóng góp nhóm](docs/team.md)

## Chạy trên Windows

Cài Python 3.12, rồi chạy từ thư mục dự án:

```powershell
.\run_first_time.bat
```

Mở http://127.0.0.1:8000. Những lần sau chạy `.\run.bat`. Nếu đã có `.venv` của bản trước, chạy lại `run_first_time.bat` để cài thư viện của web. Cài Tesseract riêng và thêm chương trình `tesseract` vào PATH để bật phương pháp đối chiếu Tesseract. Hai phương pháp còn lại chạy với các gói trong `requirements.txt`.

- **Tải ảnh** hoặc **Tải video** để chọn tệp.
- Chế độ **Video mẫu cục bộ** đọc `uploads/12.mp4`. Có thể đặt biến môi trường `ALPR_DEFAULT_VIDEO` thành đường dẫn video khác trước khi chạy server.
- Ảnh cắt và video kết quả được lưu trong `outputs/`. Xóa thư mục sau buổi demo nếu cần dọn dữ liệu. Ứng dụng chạy cục bộ. Khi xử lý video, mỗi dòng tương ứng với một biển trên một khung hình được lấy mẫu.

Linux/macOS có thể chạy `python -m uvicorn app:app --host 127.0.0.1 --port 8000` sau khi cài các gói trong `requirements.txt`.

## Kiểm tra nhanh

```powershell
.\.venv\Scripts\python.exe check_algorithms.py
.\.venv\Scripts\python.exe check_theory.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe main.py --image data/images/anh_gia_lap.png --no-display
```

CLI lưu ảnh trung gian và ảnh biển số trong `results/`. Dùng `--camera 0` để chụp và xử lý từng khung hình bằng phím **S**. Ảnh giả lập chứa biển `30F12345` và chỉ dùng để kiểm thử.

## Kiểm thử thuật toán bằng GoogleTest

Cần CMake 3.24 trở lên và trình biên dịch C++17. Trên Windows, có thể dùng workload **Desktop development with C++** của Visual Studio 2022. Từ thư mục dự án đã có `.venv` và cài `requirements.txt`, chạy trong PowerShell có lệnh `cmake`:

```powershell
cmake -S tests/gtest -B build/gtest "-DPython3_EXECUTABLE=$($PWD.Path)\.venv\Scripts\python.exe"
cmake --build build/gtest --config Release
ctest --test-dir build/gtest -C Release --output-on-failure
```

CMake tải GoogleTest ở lần cấu hình đầu nếu máy chưa có sẵn. CTest chạy mã Python của dự án để lấy kết quả mỗi lần kiểm thử, rồi GoogleTest so với giá trị kỳ vọng cho Sobel, hình thái học, IoU và cú pháp biển số. Không cần chạy server web cho bộ kiểm thử này.

## Thuật toán

1. **Định vị** (`src/preprocessing.py`, `src/detection.py`). Sobel Gx, top-hat và closing tự cài đặt bằng NumPy. Kết hợp biên và tương phản, ngưỡng Otsu, tìm contour theo nhiều kích thước kernel. Kernel nhỏ giữ cụm nét ở biển xa. Dò contour qua nhiều ngưỡng sáng để căn biên, rồi xếp hạng theo cụm nét giống hàng ký tự một hoặc hai dòng. Phép min/max của kernel chữ nhật được tách theo hai trục để giảm chi phí tính toán. Tọa độ hộp trả về theo ảnh gốc.
2. **Hiệu chỉnh và tách** (`src/deskew.py`, `src/segmentation.py`). Hough ước lượng góc nghiêng trong mặt phẳng. Otsu và histogram chiếu tách một hoặc hai dòng và các ký tự. Ảnh nghiêng phối cảnh mạnh có thể cần hiệu chỉnh thêm.
3. **Đọc và kiểm tra** (`src/recognition.py`). So khớp mẫu bằng cosine trên ảnh ký tự đã chuẩn hóa. HOG + k-NN lấy ba láng giềng có trọng số. So sánh với Tesseract trên cùng tập ảnh có nhãn. Cú pháp kiểm tra mã khu vực và seri theo các dạng biển dân sự thông dụng, đồng thời thử sửa các cặp dễ nhầm theo vị trí. Biển đặc biệt nằm ngoài phạm vi bộ quy tắc.
4. **Luồng dùng chung** (`src/pipeline.py`). CLI, web và đánh giá dùng cùng mã. Bản này dùng thuật toán xử lý ảnh truyền thống để định vị biển số. Hai trọng số YOLO của bản tham khảo không cần cho luồng chính.

Hai bộ nhận dạng mặc định dùng mẫu font OpenCV kết hợp ngân hàng mẫu ký tự tách từ tập **huấn luyện** Vietnamese License Plate OCR v1. Mẫu được gán nhãn tự động bằng cách ghép thứ tự ký tự với nhãn toàn biển khi số lượng khớp. Quá trình tạo mẫu loại các chuỗi xuất hiện ở tập validation. Nguồn và giấy phép được ghi trong [models/NOTICE.md](models/NOTICE.md).

Để bổ sung mẫu do nhóm gán nhãn, đặt `ALPR_GLYPHS` trỏ tới thư mục dạng `A/*.png`, `0/*.png`, … với ký tự sáng trên nền đen. Khởi động lại ứng dụng sau khi thay mẫu. Giữ ảnh và ký tự từ tập đánh giá tách khỏi các mẫu này.

## Tái chạy phép đo OCR công khai

Tải [Vietnamese License Plate OCR v1](https://www.kaggle.com/datasets/wirqhuy/vietnamese-license-plate-ocr) dưới dạng ZIP. Lệnh đầu tái tạo ngân hàng mẫu đã đi kèm repo. Lệnh sau lấy 100 biển khác nhau trong validation với seed 14 và ghi kết quả theo ảnh vào CSV.

```powershell
.\.venv\Scripts\python.exe prepare_glyphs.py vietnamese-license-plate-ocr.zip
.\.venv\Scripts\python.exe evaluate_crops.py vietnamese-license-plate-ocr.zip --methods template hog tesseract
```

| Phương pháp | Đúng cả biển trước khi sửa | Đúng cả biển sau khi sửa | CER sau khi sửa |
|---|---:|---:|---:|
| So khớp mẫu | 0/100 | 10/100 | 64,32% |
| HOG + k-NN | 0/100 | 18/100 | 58,64% |
| Tesseract | 10/100 | 10/100 | 75,19% |

Đây là phép đo OCR trên ảnh biển cắt sẵn, độc lập với định vị. Dùng `--layout-labels docs/public_crop_layouts.csv` để xem riêng biển một dòng và hai dòng trên cùng 100 ảnh. [Cách gán nhãn bố cục và kết quả theo nhóm](docs/recognition.md). Số liệu ảnh tự chụp cần đo theo mục dưới.

## Tái chạy phép đo định vị công khai

Lấy thư mục `Dataset/Valid` tại phiên bản [`1f23fbc` của bộ dữ liệu UET](https://github.com/ng-d-ng-may-tinh-K62-UET-M1/yolo-dataset/tree/1f23fbcf8939f5f04776f2f2762f7e273a5e2c67). Đặt ảnh và nhãn YOLO cùng tên vào cùng thư mục. Phép đo dùng một hộp chuẩn trên mỗi ảnh:

```powershell
.\.venv\Scripts\python.exe evaluate_detection.py data/private/uet/Dataset/Valid
```

| Chỉ số trên cùng 100 ảnh | Bộ định vị ở `3900f4e` | Bản hiện tại |
|---|---:|---:|
| Khung đứng đầu đạt IoU ≥ 0,5 | 43/100 | 80/100 |
| IoU trung bình của khung đứng đầu | 0,3703 | 0,6918 |
| Khung đứng đầu đạt ngưỡng khi biển cao dưới 30 px trong ảnh gốc | 7/28 | 20/28 |
| Có ít nhất một trong 8 đề xuất đạt IoU ≥ 0,5 | 51/100 | 85/100 |

Phép đo trên đánh giá bộ định vị trước OCR. Các ngưỡng được thử trên một nhóm ảnh khác, đã loại ảnh trùng và ảnh gần trùng với `Valid` theo băm ảnh. Không đưa ảnh nguồn hay CSV chi tiết vào kho mã.

## Đánh giá trên dữ liệu thật

Dùng bộ ảnh công khai có quyền sử dụng và ít nhất **200 ảnh nhóm tự chụp** theo yêu cầu đề tài. Ghi nguồn ảnh và tách tập theo cảnh hoặc xe trước khi chọn tham số. Giữ ảnh tự chụp và nhãn trong `data/private/` nếu dùng repo công khai.

Để gán nhãn trên Windows, đặt ảnh của mỗi tập vào một thư mục dưới `data/private/`. Ví dụ, với tập đánh giá:

```powershell
.\.venv\Scripts\python.exe annotate_dataset.py data/private/images/test --split test --metadata
```

Khoanh vùng biển bằng chuột, nhấn Enter và nhập chuỗi đọc từ ảnh gốc. Chạy lại lệnh để tiếp tục từ các ảnh chưa gán nhãn. Dùng `--split train` hoặc `--split val` với thư mục tương ứng. Thêm `--metadata` để ghi bố cục biển, ánh sáng và góc chụp cho bảng kết quả theo nhóm. Mỗi ảnh trong quy trình này có một biển cần gán nhãn.

Tạo manifest JSONL UTF-8, mỗi dòng là một ảnh có một biển đã gán nhãn. `image` tính từ thư mục chứa manifest. `bbox` là `[x, y, rộng, cao]` trong ảnh gốc. Ví dụ minh họa cấu trúc:

```json
{"image":"images/anh_001.jpg","bbox":[312,197,145,38],"plate":"30F-123.45","split":"test","source":"tu-chup"}
```

```powershell
.\.venv\Scripts\python.exe evaluate.py data/private/labels.jsonl --split test --methods template hog tesseract --output results/evaluation.csv --report-dir results/report
```

CSV lưu IoU định vị, IoU của kết quả cuối, chuỗi dự đoán, số lỗi chỉnh sửa ký tự và thời gian từng ảnh. Console in trung bình IoU, tỷ lệ định vị IoU ≥ 0,5, tỷ lệ đúng cả biển, CER và thời gian theo phương pháp. Chỉ tính kết quả OCR đúng nếu khung khớp nhãn với IoU ≥ 0,5. Khi báo cáo, ghi cấu hình máy, kích thước tập và phân tích các trường hợp sai. Bộ mã nguồn chưa kèm bộ ảnh thực và số liệu thực nghiệm của nhóm.

## Kiểm thử web bằng Playwright

Trong PowerShell tại thư mục dự án, cài bộ kiểm thử và Chromium:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m playwright install chromium
.\run.bat
```

Giữ server chạy và thực thi trong cửa sổ PowerShell thứ hai:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/e2e -v
```

Các ca kiểm thử tải ảnh mẫu, xử lý lỗi ảnh hỏng và tải video kết quả. Có thể đặt `ALPR_TEST_URL` nếu server kiểm thử chạy trên cổng khác.
