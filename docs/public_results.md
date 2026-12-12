# Kết quả và phân tích lỗi trên dữ liệu công khai

![So sánh tỷ lệ định vị và OCR trên dữ liệu công khai](figures/public-comparison.png)

Phép đo định vị dùng 100 ảnh toàn cảnh trong UET `Dataset/Valid`. Thành công là khung đứng đầu có IoU ≥ 0,5. Biển nhỏ trong bảng là biển có hộp chuẩn cao dưới 30 px ở ảnh gốc. Ba trường hợp dưới đây được kiểm tra trên bộ định vị cải thiện ở commit `7ad61a8`. [Nguồn ảnh và nhãn](https://github.com/ng-d-ng-may-tinh-K62-UET-M1/yolo-dataset/tree/1f23fbcf8939f5f04776f2f2762f7e273a5e2c67/Dataset/Valid)

| Ảnh | IoU khung đầu | IoU tốt nhất trong tối đa 8 đề xuất | Quan sát |
|---|---:|---:|---|
| `21.jpg` | 0,465 | 0,920 | Khung đầu bao cả một phần cản xe. Một đề xuất khác bám sát nhãn chuẩn nhưng xếp sau. Đây là lỗi xếp hạng. |
| `32.jpg` | 0,384 | 0,384 | Hộp phát hiện rộng 135 × 39 px, trong khi nhãn là 101 × 20 px. Hộp bao đúng vùng trung tâm nhưng lấy cả vùng nền cận kề. Đây là lỗi căn biên. |
| `39.jpg` | 0,000 | 0,000 | Khung đứng đầu nằm ở cụm đèn. Các đề xuất được trả về đều không giao vùng biển có nhãn. Đây là ca lẫn nhiễu nền và bỏ sót biển. |

OCR được đo trên 100 biển cắt sẵn, lấy mẫu với seed 14 từ tập validation của bộ OCR công khai. Hai phép đo dùng hai tập ảnh khác nhau. Kết quả OCR không dùng để suy ra tỷ lệ đọc đúng toàn luồng trên ảnh toàn cảnh. [Nguồn OCR](https://www.kaggle.com/datasets/wirqhuy/vietnamese-license-plate-ocr)

Tái chạy bằng `evaluate_detection.py` và `evaluate_crops.py` theo README. Khi có bộ ảnh tự chụp, chạy `evaluate.py` trên ảnh toàn cảnh kèm nhãn khung và chuỗi rồi điền kết quả vào Chương 4. Các chỉ số công khai ở đây không tính vào yêu cầu 200 ảnh nhóm tự chụp.
