# Tách và nhận dạng ký tự biển số

`src/segmentation.py` nhận vùng biển BGR đã hiệu chỉnh nghiêng, rồi thử cả hai hướng tương phản bằng Otsu và ngưỡng thích nghi. Thành phần liên thông được lọc để bỏ khung biển và các đốm quá nhỏ. Histogram chiếu theo hàng tìm dải văn bản, sau đó histogram theo cột xác định từng ký tự. Bộ tách xét cả bố cục một dòng lẫn hai dòng. Khi một dải quá rộng, thuật toán tìm cực tiểu của histogram cột để thử tách ký tự dính. Các ứng viên được xếp hạng theo số ký tự hợp lý trong từng dòng và tỷ lệ vùng biển.

```mermaid
flowchart LR
    A["Vùng biển đã hiệu chỉnh"] --> B["Các mặt nạ Otsu và ngưỡng thích nghi"]
    B --> C["Lọc thành phần liên thông"]
    C --> D["Chiếu hàng và cột"]
    D --> E["Tách và chuẩn hóa ký tự"]
    E --> F["So khớp mẫu hoặc HOG + k-NN"]
    F --> G["Ghép theo dòng và kiểm tra cú pháp"]
    A --> H["Tesseract đọc trực tiếp vùng biển"]
    H --> G
```

## Phương pháp nhận dạng

| Phương pháp | Cách đọc |
|---|---|
| So khớp mẫu | Co ảnh ký tự vào khung 24 × 32, giữ tỷ lệ. Chuẩn hóa vector pixel và chọn mẫu có độ tương đồng cosine lớn nhất. |
| HOG + k-NN | Tính HOG với ô 4 × 4, khối 8 × 8, bước 4 × 4 và 9 hướng. Ba mẫu gần nhất bỏ phiếu theo trọng số nghịch đảo khoảng cách. |
| Tesseract | Phóng lớn, nhị phân hóa vùng biển và gọi Tesseract với tập ký tự chữ và số. Làm mốc so sánh trên cùng vùng biển. |

Hai phương pháp đầu dùng mẫu tạo từ phông chữ OpenCV và ngân hàng ký tự tách từ tập huấn luyện. Tập huấn luyện loại các chuỗi trùng với validation. Xem [nguồn và giấy phép của mẫu ký tự](../models/NOTICE.md).

Với so khớp mẫu và HOG + k-NN, chương trình đọc trong từng dòng từ trái sang phải và các dòng từ trên xuống dưới. Hậu xử lý chuẩn hóa dấu phân cách và xét chữ hoặc số theo vị trí trong mã vùng, sê-ri và hậu tố. Ví dụ, chuỗi giả lập `3DF-12B45` được đọc là `30F12845`, vì `D` và `B` nằm ở vị trí số. Trạng thái cú pháp chỉ phản ánh quy tắc triển khai cho dạng biển dân sự thông dụng. Một chuỗi đúng cú pháp vẫn có thể đọc sai ký tự.

## Kiểm thử và tái lập

Tại thư mục dự án, chạy hai bộ kiểm thử Python. Các ảnh dựng sẵn kiểm tra biển một dòng có dấu phân cách, biển hai dòng, tương phản đảo, ảnh cắt sát và thứ tự ghép ký tự.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_segmentation.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_recognition.py -v
```

Dùng `evaluate_crops.py` trên [Vietnamese License Plate OCR v1](https://www.kaggle.com/datasets/wirqhuy/vietnamese-license-plate-ocr) để đo riêng bước OCR trên vùng biển đã cắt. Bộ ảnh toàn cảnh cần nhãn hộp và chuỗi biển để đánh giá toàn luồng. Với dữ liệu nhóm tự chụp, ghi `layout` là `mot-dong` hoặc `hai-dong` theo quan sát khi gán nhãn. `evaluate.py` dùng nhãn này khi xuất bảng theo bố cục. [Hướng dẫn dữ liệu và chạy báo cáo](data.md)

## Kết quả theo bố cục trên tập OCR công khai

Trong 100 ảnh cắt sẵn được chọn theo 100 chuỗi khác nhau ở tập validation, với seed 14, bố cục được gán bằng quan sát ảnh gốc trước khi đối chiếu kết quả OCR. Có 38 biển một dòng, 56 biển hai dòng và 6 ảnh không xác định rõ bố cục. [Tệp nhãn bố cục](public_crop_layouts.csv) chỉ lưu tên ảnh tương đối và bố cục. Ảnh không rõ bố cục vẫn được tính trong kết quả chung.

```powershell
.\.venv\Scripts\python.exe evaluate_crops.py vietnamese-license-plate-ocr.zip --count 100 --seed 14 --methods template hog tesseract --layout-labels docs/public_crop_layouts.csv
```

| Phương pháp | Đúng toàn biển một dòng | CER một dòng | Đúng toàn biển hai dòng | CER hai dòng |
|---|---:|---:|---:|---:|
| So khớp mẫu | 3/38 | 66,78% | 7/56 | 59,11% |
| HOG + k-NN | 4/38 | 62,63% | 14/56 | 51,91% |
| Tesseract | 5/38 | 63,67% | 5/56 | 79,66% |

Cả ba phương pháp đều đọc sai 6/6 ảnh không rõ bố cục. Trên mẫu này, HOG + k-NN đọc đúng 14/56 biển hai dòng và có CER thấp nhất trong nhóm đó. Cỡ mẫu, chất lượng cắt, ánh sáng và phối cảnh của từng nhóm ảnh có thể khác nhau. Các tỷ lệ trên mô tả phép đo OCR công khai này.

## Giới hạn

Nét mờ, chói, ký tự dính và biển bị bóp méo phối cảnh có thể làm sai các ngưỡng hoặc đỉnh của histogram. Với ảnh hai dòng, lỗi tìm ranh giới giữa các hàng có thể làm đảo hoặc bỏ ký tự. Bộ kiểm thử ảnh dựng kiểm tra hành vi khi đầu vào khớp những ca đã định nghĩa. Độ ổn định trên ảnh tự chụp cần được đo bằng dữ liệu có nhãn của nhóm.
