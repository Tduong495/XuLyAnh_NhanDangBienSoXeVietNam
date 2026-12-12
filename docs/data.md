# Dữ liệu và kết quả thực nghiệm

Nhóm cần ít nhất **200 ảnh tự chụp** để hoàn thành phần thực nghiệm theo đề bài. Dùng thêm dữ liệu công khai để đối chiếu; ghi nguồn và lưu các số liệu riêng theo từng tập. Tập OCR công khai đã cắt biển chỉ dùng để đo nhận dạng trên vùng biển; tập định vị công khai chỉ có nhãn hộp để đo IoU. Dùng ảnh gốc có cả hộp và chuỗi biển khi đo toàn hệ thống.

## Thu thập và chia dữ liệu

1. Chuẩn bị ảnh ô tô, xe máy, biển một dòng và hai dòng, với nhiều điều kiện ánh sáng và góc chụp.
2. Chia ảnh thành các thư mục `data/private/images/train`, `data/private/images/val` và `data/private/images/test`. Đặt ảnh cùng xe, cảnh hoặc đoạn video vào cùng một tập. Dùng `train` để huấn luyện, `val` để chọn tham số và chỉ dùng `test` để báo cáo kết quả cuối.
3. Gán một hộp `[x, y, rộng, cao]` theo pixel ảnh gốc và nhập đúng chuỗi biển cho mỗi ảnh. Dùng `annotate_dataset.py` để khoanh bằng chuột và tạo hoặc tiếp tục tệp nhãn:

```powershell
.\.venv\Scripts\python.exe annotate_dataset.py data/private/images/test --split test --metadata
```

Giữ ảnh gốc, tệp nhãn và kết quả theo ảnh trong vùng riêng. Khi đưa ảnh minh họa vào báo cáo, che các khuôn mặt và thông tin nhận dạng không cần thiết.

## Định dạng nhãn và nhóm phân tích

Trình đánh giá nhận tệp JSONL, mỗi dòng là một bản ghi. Các trường `image`, `bbox`, `plate` và `split` là bắt buộc. `image` được tính từ thư mục của tệp nhãn. Điền các trường tùy chọn `source`, `lighting`, `angle` và `layout` theo ảnh gốc để có thống kê theo nhóm. Dùng `--metadata` để ghi nhanh nhóm ánh sáng (`ngay`, `toi`, `choi`), góc chụp (`thang`, `nghieng`) và dạng biển (`mot-dong`, `hai-dong`). Bỏ trống một mục nếu chưa phân loại được. Có thể điền thêm `source` theo nguồn ảnh trong tệp JSONL.

Ví dụ minh họa định dạng. Các giá trị bên dưới chỉ là ví dụ:

```json
{"image":"images/test/anh_001.jpg","bbox":[312,197,145,38],"plate":"30F-123.45","split":"test","source":"tu-chup","lighting":"toi","angle":"nghieng","layout":"mot-dong"}
```

## Chạy và đọc kết quả

```powershell
.\.venv\Scripts\python.exe evaluate.py data/private/labels.jsonl --split test --methods template hog tesseract --output results/evaluation.csv --report-dir results/report
```

Tesseract cần được cài riêng và có trong `PATH`. Có thể chạy với `--methods template hog` để thử luồng trước. Trình đánh giá nạp trước mẫu ký tự cho hai phương pháp nội bộ. Thời gian ghi lại gồm phát hiện và nhận dạng trong `analyze`, không tính đọc ảnh, xuất CSV hoặc tạo biểu đồ. Thời gian Tesseract bao gồm khởi động chương trình OCR mỗi lần gọi.

- `evaluation.csv` lưu từng ảnh và từng phương pháp, gồm hộp chuẩn, hộp dự đoán, IoU, chuỗi biển, độ phân giải, nhóm và thời gian.
- `report/summary.json` lưu chỉ số gộp, môi trường chạy và số lỗi theo giai đoạn.
- `report/groups.csv` lưu các chỉ số cho từng giá trị nhóm có nhãn, kèm số ảnh mỗi nhóm. Ảnh thiếu nhãn nhóm vẫn được tính trong kết quả chung.
- `report/failures.csv` ghi tối đa ba ảnh sai đại diện. Chương trình ưu tiên những giai đoạn lỗi khác nhau và lưu mô tả, khung, IoU và chuỗi để kiểm tra lại trên ảnh gốc.
- `report/report.html` hiển thị tỷ lệ định vị và nhận dạng theo phương pháp cùng mô tả các ca sai. Trang này dùng số liệu tổng hợp và không chứa chuỗi biển hay ảnh gốc.

Định vị đạt nếu hộp đứng đầu khớp nhãn với IoU ≥ 0,5. Một kết quả nhận dạng đúng toàn biển cần vừa đạt ngưỡng IoU vừa đúng cả chuỗi. CER là tổng số phép thay, chèn, xóa chia cho tổng số ký tự chuẩn. Ảnh có IoU dưới ngưỡng đóng góp một chuỗi dự đoán rỗng khi tính CER. Chỉ số `ocr_exact_on_matched` dùng riêng số ảnh có khung khớp làm mẫu số.

Khi viết phần phân tích, mở các ảnh trong `failures.csv` để xác nhận nguyên nhân cụ thể như biển nhỏ, ngược sáng, góc nghiêng, tách thiếu ký tự hoặc nhầm ký tự. Công cụ xác định giai đoạn đầu tiên bị lỗi theo kết quả đo. Nhóm cần xác nhận bằng mắt nguyên nhân trên ảnh và đưa ít nhất ba trường hợp đã kiểm chứng vào báo cáo nếu có đủ ca sai.
