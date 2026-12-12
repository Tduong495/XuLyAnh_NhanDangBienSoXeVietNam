# Đề tài 14 · Nhận dạng biển số xe Việt Nam

**Trạng thái bản thảo.** Mã nguồn và kết quả đo công khai đã có bằng chứng. Nhóm xác nhận hiện chưa có bộ ảnh tự chụp. Cần điền thông tin trang bìa và thực hiện mục 4.4 trước khi nộp bản đáp ứng đầy đủ yêu cầu.

| Thông tin trang bìa | Nội dung |
|---|---|
| Trường, khoa, môn học và lớp | Nhóm điền theo mẫu báo cáo của giảng viên |
| Giảng viên hướng dẫn | Nhóm điền |
| Tên nhóm và thành viên | Nhóm điền họ tên, mã sinh viên và vai trò thật |
| Ngày nộp và phiên bản mã nguồn | Nhóm ghi ngày và mã commit thực tế dùng để đánh giá |

## Tóm tắt

Đề tài xây dựng hệ thống nhận dạng biển số xe trên ảnh và khung hình video. Hệ thống tìm vùng biển bằng xử lý ảnh truyền thống, hiệu chỉnh độ nghiêng, tách ký tự và nhận dạng. Hai phương pháp tách và nhận dạng ký tự là so khớp mẫu và HOG kết hợp k-NN. Tesseract được dùng để đối chiếu. Trên 100 ảnh công khai toàn cảnh, khung đứng đầu đạt IoU ≥ 0,5 ở 80 ảnh. Trên một tập 100 ảnh biển đã cắt sẵn khác, HOG + k-NN đọc đúng toàn biển ở 18 ảnh. Hai kết quả đo các công đoạn khác nhau của hệ thống.

## Chương 1 · Tổng quan và phạm vi

### 1.1. Bài toán

Cho ảnh xe hoặc video, hệ thống cần tìm vùng biển số có khả năng xuất hiện và đọc dãy ký tự theo thứ tự. Các yếu tố ảnh hưởng gồm độ phân giải của biển trong ảnh, độ tương phản, ánh sáng không đều, xoay nghiêng và cấu trúc một hoặc hai dòng.

### 1.2. Đầu vào và đầu ra

Đầu vào gồm ảnh màu hoặc video và phương pháp OCR được chọn. Đầu ra là khung tọa độ trên ảnh gốc, ảnh vùng biển đã hiệu chỉnh, chuỗi ký tự và trạng thái cú pháp. Với video, hệ thống bổ sung thời điểm của khung hình và có thể xuất video AVI đã đánh dấu. Đề tài tập trung vào biển dân sự có cú pháp thông dụng được biểu diễn trong mã nguồn.

## Chương 2 · Cơ sở lý thuyết

Phép Sobel Gx ước lượng biến thiên cường độ theo chiều ngang, qua đó làm nổi các biên dọc của ký tự. Phép erosion lấy cực tiểu theo lân cận, dilation lấy cực đại. Opening kết hợp erosion rồi dilation, còn closing theo thứ tự ngược lại. White top-hat lấy hiệu ảnh ban đầu với ảnh sau opening. Hệ thống dùng histogram chiếu trên ảnh nhị phân để xác định các dải điểm ảnh tương ứng với hàng chữ và cột ký tự.

Đặc trưng HOG biểu diễn phân bố hướng gradient theo không gian. Với HOG + k-NN, hệ thống đo khoảng cách giữa đặc trưng truy vấn và các mẫu gần nhất. So khớp mẫu dùng độ tương tự cosine của ảnh ký tự đã chuẩn hóa. Phép Hough trên các đoạn thẳng hỗ trợ ước lượng góc xoay trong mặt phẳng. Công thức, ví dụ tính tay và đối chiếu số nằm trong [tài liệu cơ sở lý thuyết](theory.md).

## Chương 3 · Thiết kế và cài đặt

### 3.1. Kiến trúc hệ thống

Giao diện HTML/CSS/JavaScript trao đổi tệp và dữ liệu JSON với FastAPI cục bộ. API gọi cùng hàm xử lý ảnh mà CLI và công cụ đánh giá dùng. Với video, chương trình lặp trên các khung hình được lấy mẫu. Xem [sơ đồ kiến trúc và mô tả API](architecture.md).

### 3.2. Định vị và hiệu chỉnh biển số

Bộ định vị xây dựng bản đồ biên và độ tương phản bằng Sobel và top-hat. Các phép đóng ảnh nhị phân với kernel khác kích thước nối nét chữ và tạo ứng viên qua contour. Ứng viên được chấm bằng hình học, mật độ biên và dấu hiệu có các hàng ký tự, sau đó trả tọa độ về hệ quy chiếu ảnh gốc. Trên vùng đã cắt, các đoạn thẳng gần ngang từ biến đổi Hough được dùng để ước lượng góc. Ảnh cắt được xoay quanh tâm trước OCR.

### 3.3. Tách và nhận dạng

Hai nhánh so khớp mẫu và HOG + k-NN thử các phương án nhị phân hóa. Histogram theo hàng tìm dòng, histogram theo cột tách nét chữ. Ảnh ký tự được chuẩn hóa và so với mẫu. Chuỗi dự đoán được ghép theo thứ tự dòng rồi kiểm tra cú pháp. Nhánh đối chiếu Tesseract đọc trực tiếp vùng biển đã cắt. Xem [tài liệu nhận dạng và minh họa kiểm thử](recognition.md).

### 3.4. Tích hợp và giao diện

Giao diện cho phép chọn ảnh, video và phương pháp nhận dạng. API trả ảnh khoanh vùng, ảnh cắt và trạng thái cú pháp. Với video, người dùng đặt bước lấy mẫu và chọn lưu đầu ra AVI. Có thể trình diễn ảnh giả lập của repo để kiểm tra luồng từ giao diện tới thuật toán. Các thao tác trình diễn nằm trong [tài liệu kiến trúc](architecture.md#trình-diễn-và-bàn-giao).

### 3.5. Kiểm thử và kiểm chứng

Kiểm thử thuật toán đối chiếu phép xử lý NumPy với OpenCV. Kiểm thử hồi quy sử dụng ảnh giả lập một dòng, biển nhỏ, biển hai dòng bị xoay và ảnh trống. GoogleTest kiểm chứng kết quả của các hàm Python theo các ca dựng được. Playwright kiểm tra tải ảnh, báo lỗi khi ảnh hỏng và tải video đã đánh dấu. Danh sách lệnh chạy nằm trong [README](../README.md).

## Chương 4 · Phương pháp và kết quả thực nghiệm

### 4.1. Chỉ số

- **IoU** là diện tích giao chia cho diện tích hợp giữa hộp dự đoán và hộp chuẩn. Điểm đo định vị đếm ảnh có khung đứng đầu đạt IoU ≥ 0,5.
- **Đúng toàn biển** là tỷ lệ chuỗi dự đoán bằng chuỗi chuẩn sau khi chuẩn hóa. Khi đánh giá toàn luồng, chuỗi chỉ được tính đúng nếu vùng tương ứng đạt IoU ≥ 0,5.
- **CER** là tổng khoảng cách chỉnh sửa ký tự chia cho tổng số ký tự chuẩn. Khoảng cách chỉnh sửa tính các phép chèn, xóa và thay ký tự.
- **Thời gian xử lý** được đo theo cùng cấu hình máy, phiên bản thư viện và tập ảnh khi so sánh các phương pháp.

### 4.2. Phép đo định vị công khai

Đo trên 100 ảnh trong `Dataset/Valid` của bộ dữ liệu UET ở phiên bản `1f23fbc`. Kết quả so sánh bộ định vị cũ ở `3900f4e` với bộ đã cập nhật ở `7ad61a8`.

| Chỉ số | `3900f4e` | `7ad61a8` |
|---|---:|---:|
| Khung đứng đầu đạt IoU ≥ 0,5 | 43/100 | 80/100 |
| IoU trung bình của khung đứng đầu | 0,3703 | 0,6918 |
| Khung đứng đầu đạt ngưỡng khi biển cao dưới 30 px | 7/28 | 20/28 |
| Có đề xuất đạt ngưỡng trong 8 đề xuất | 51/100 | 85/100 |

Kết quả cho thấy số hộp đứng đầu khớp nhãn tăng trên cùng tập ảnh. Vẫn còn 20/100 ảnh có hộp đứng đầu dưới ngưỡng. Hai lượt đo lại trên Cloud ghi thời gian trung vị của khâu định vị lần lượt là 28,6 ms và 24,8 ms mỗi ảnh. So sánh thời gian này dùng cùng máy và dữ liệu, và chỉ tính bước định vị. Lệnh tái chạy và phiên bản dữ liệu được ghi trong [README](../README.md#tái-chạy-phép-đo-định-vị-công-khai). [Tập ảnh UET đúng phiên bản](https://github.com/ng-d-ng-may-tinh-K62-UET-M1/yolo-dataset/tree/1f23fbcf8939f5f04776f2f2762f7e273a5e2c67/Dataset/Valid)

[Biểu đồ so sánh và ba ca định vị sai đã phân tích](public_results.md).

### 4.3. Phép đo nhận dạng trên biển đã cắt

Chọn 100 chuỗi biển khác nhau từ tập validation của Vietnamese License Plate OCR v1 với seed 14. Ngân hàng mẫu ký tự được tạo từ tập train và bỏ các chuỗi xuất hiện trong validation. Cột sau sửa dùng phần OCR ở `3900f4e`. Dùng lệnh [tái chạy phép đo OCR công khai](../README.md#tái-chạy-phép-đo-ocr-công-khai) với đúng tệp ZIP nguồn để tái lập 100 mẫu.

| Phương pháp | Đúng toàn biển trước sửa | Đúng toàn biển sau sửa | CER sau sửa |
|---|---:|---:|---:|
| So khớp mẫu | 0/100 | 10/100 | 64,32% |
| HOG + k-NN | 0/100 | 18/100 | 58,64% |
| Tesseract | 10/100 | 10/100 | 75,19% |

Trong phép đo này, HOG + k-NN đạt tỷ lệ đúng toàn biển cao nhất. Tỷ lệ 18/100 cho thấy kết quả đọc ký tự còn hạn chế, kể cả khi đầu vào đã được cắt sẵn. [Vietnamese License Plate OCR v1](https://www.kaggle.com/datasets/wirqhuy/vietnamese-license-plate-ocr)

### 4.4. Thực nghiệm toàn luồng trên ảnh nhóm tự chụp

**Nhóm chưa có ảnh tự chụp.** Thu thập ít nhất 200 ảnh tự chụp theo yêu cầu đề tài và lưu nhãn trong thư mục riêng. Mỗi nhãn dùng một hộp bao vùng biển và chuỗi thực tế. Ghi nhận nguồn, bố cục biển, điều kiện ánh sáng và góc chụp. Chia ảnh theo xe hoặc cảnh để giảm trùng lặp giữa các tập. Chi tiết thao tác nằm trong [hướng dẫn dữ liệu](data.md).

| Nội dung cần có | Trạng thái |
|---|---|
| Số ảnh toàn bộ và số ảnh theo tập, nguồn, ánh sáng, góc và bố cục | Chờ manifest của nhóm |
| IoU, tỷ lệ đúng toàn biển, CER và thời gian của từng phương pháp | Chờ chạy trên tập test đã gán nhãn |
| Biểu đồ và ít nhất 3 ca sai có ảnh minh họa được phép chia sẻ | Chờ đánh giá và đối chiếu với ảnh gốc |

Phân tích mỗi ca sai theo chuỗi xử lý. Kiểm tra hộp dự đoán so với nhãn, xem ảnh sau hiệu chỉnh, đối chiếu thứ tự ký tự được tách và xác định lỗi so khớp. Ghi nguyên nhân quan sát được cùng mã ảnh nội bộ. Việc phân tích cần dựa vào ảnh và kết quả đã lưu.

## Chương 5 · Kết luận và hướng phát triển

Dự án đã xây dựng được luồng nhận dạng từ ảnh và video, với mã nguồn, giao diện và công cụ đo riêng từng công đoạn. Kết quả công khai ghi nhận cải thiện đáng kể ở bước định vị. Chất lượng OCR còn hạn chế và cần kiểm chứng toàn luồng trên ảnh nhóm chụp. Các hướng cải tiến gồm tăng số mẫu ký tự thật có nhãn, xử lý méo phối cảnh, đánh giá độ ổn định trên ảnh thiếu sáng và thử tổng hợp dự đoán giữa các khung hình video.

## Trước khi nộp

- Điền trang bìa và phân công thực tế. Ghi commit cho cả kết quả đo và bản demo.
- Xác nhận nhóm đã duyệt các PR được dùng trong bản nộp. Lưu kết quả kiểm thử và nhật ký lệnh.
- Bổ sung số liệu, biểu đồ và ca sai từ ảnh tự chụp. Kiểm tra quyền sử dụng trước khi đưa ảnh lên tài liệu hoặc báo cáo.
- Tái chạy demo bằng một ảnh và một video. Đảm bảo máy trình diễn cài thư viện và có Tesseract nếu dùng phương pháp đối chiếu.
