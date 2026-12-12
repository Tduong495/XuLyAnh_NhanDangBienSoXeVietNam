# Cơ sở lý thuyết và kiểm chứng thuật toán

Tài liệu hỗ trợ Chương 2 và mục 3.5 của báo cáo. Mã định vị và nhận dạng có thể được chạy độc lập qua CLI, dịch vụ web hoặc bộ thực nghiệm.

## Tiền xử lý và biên dọc

Ảnh màu được đổi sang ảnh xám theo trọng số độ chói. Với thứ tự kênh BGR của OpenCV, $I(x,y)\approx 0.114B+0.587G+0.299R$. Bộ lọc Gaussian $3\times3$ giảm nhiễu trước khi tính biên trong bộ định vị.

Sobel theo trục $x$ phản hồi mạnh khi độ sáng biến đổi ngang, như tại cạnh dọc của nét chữ. Mã tính đáp ứng có dấu trên ma trận kiểu `int16`, lấy trị tuyệt đối rồi giới hạn về $[0,255]$.

$$
K_x =
\begin{bmatrix}
-1 & 0 & 1\\
-2 & 0 & 2\\
-1 & 0 & 1
\end{bmatrix},
\qquad
G_x(x,y)=\sum_{j=-1}^{1}\sum_{i=-1}^{1}K_x[j+1,i+1]I(x+i,y+j).
$$

Quy tắc `BORDER_REFLECT_101` phản chiếu không lặp phần tử mép. Ví dụ hàng `[10, 20, 30]` có thêm hai giá trị ngoài biên là `20` và `20`.

## Hình thái học ảnh xám

Gọi $B$ là tập độ lệch quanh tâm của kernel phẳng hình chữ nhật. Erosion lấy giá trị nhỏ nhất trong lân cận. Dilation lấy giá trị lớn nhất. Chỉ số ngoài ảnh được đưa về điểm ảnh mép gần nhất, tương ứng `BORDER_REPLICATE`.

$$
(I\ominus B)(p)=\min_{q\in B}I(p+q),\qquad
(I\oplus B)(p)=\max_{q\in B}I(p+q).
$$

Với kernel chữ nhật, lân cận 2D là tích Descartes của hai lân cận 1D. Có thể lấy min hoặc max theo chiều ngang rồi theo chiều dọc và thu được cùng kết quả như duyệt cả hình chữ nhật.

$$
I\circ B=(I\ominus B)\oplus B,\qquad
I\bullet B=(I\oplus B)\ominus B,\qquad
T(I)=I-(I\circ B).
$$

Opening làm mất các đốm sáng nhỏ hơn kernel. White top-hat $T$ giữ phần sáng bị mất sau opening. Dự án dùng $\max(T(I),T(255-I))$ để lấy cả chi tiết sáng và chi tiết tối. Closing nối những dải biên gần nhau trong ảnh nhị phân. Ví dụ kernel $7\times3$ thu gom nét ở biển nhỏ và kernel $17\times17$ có thể nối cụm nét của hai hàng.

## Định vị và hiệu chỉnh góc

Bộ định vị kết hợp $0.75|G_x|$ với $0.25\max(T(I),T(255-I))$, sau đó dùng ngưỡng Otsu. Otsu chọn ngưỡng $t$ làm lớn nhất phương sai giữa hai lớp độ sáng, $\omega_0(t)\omega_1(t)(\mu_0(t)-\mu_1(t))^2$. Trọng số $\omega_i$ là tỷ lệ số điểm ảnh thuộc lớp và $\mu_i$ là trung bình độ sáng của lớp đó. Các contour tạo ra khung ứng viên. Mật độ biên, kích thước, tỷ lệ rộng/cao và sự thẳng hàng của nét chữ được dùng để lọc và xếp hạng.

Sau khi cắt biển, phép biến đổi Hough trên ảnh biên Canny tìm đoạn thẳng. Một đường có thể được biểu diễn bằng $\rho=x\cos\theta+y\sin\theta$, với $\theta$ là góc pháp tuyến và $\rho$ là khoảng cách có dấu đến gốc tọa độ. Với hai đầu đoạn do `HoughLinesP` trả về, mã tính góc hướng bằng $\operatorname{atan2}(y_2-y_1,x_2-x_1)$ và quy về khoảng $[-90^\circ,90^\circ)$. Trung vị góc của các đoạn trong khoảng $\pm25^\circ$ được dùng để xoay ảnh quanh tâm. Với độ lệch nhỏ hơn $0.8^\circ$, ảnh được giữ nguyên.

## Tách và nhận dạng ký tự

Ảnh biển được thử với các mặt nạ nhị phân từ Otsu và ngưỡng thích nghi. Cho $M(x,y)\in\{0,1\}$ biểu diễn nền và nét chữ, histogram theo hàng $H_y(y)=\sum_x M(x,y)$ giúp tìm dải ký tự. Histogram theo cột $H_x(x)=\sum_yM(x,y)$ giúp xác định vị trí cắt từng ký tự trong một dải. Các ký tự được đọc từ trái sang phải, hàng trên trước hàng dưới.

Mẫu ký tự được giữ tỷ lệ và đặt giữa khung rộng 24 px, cao 32 px. Hai bộ đọc của dự án dùng chung bước chuẩn hóa này.

- **So khớp mẫu.** Trải phẳng mẫu $t$ và ký tự cần nhận dạng $q$. Điểm cosine là $(q\cdot t)/(\lVert q\rVert_2\lVert t\rVert_2)$. Chọn nhãn của mẫu có điểm cao nhất.
- **HOG và k-NN.** HOG lập histogram hướng gradient, với trọng số theo độ lớn gradient. Các histogram được chuẩn hóa theo khối để giảm ảnh hưởng của độ tương phản. Dự án dùng cell $4\times4$, block $8\times8$, bước block $4\times4$, 9 bin hướng và chuẩn hóa L2-Hys. Cấu hình cho $5\times7$ block, mỗi block có $2\times2$ cell, tạo vector dài $5\cdot7\cdot4\cdot9=1260$. Bộ k-NN chọn 3 mẫu gần nhất theo khoảng cách Euclid $d$ rồi cộng phiếu $1/(0.1+d)$ theo nhãn.
- **Cú pháp.** Chuỗi nhận dạng được viết hoa, bỏ dấu phân cách và kiểm tra vị trí chữ, số và mã vùng theo các mẫu biển dân sự trong mã. Các phép thay như `D → 0` hoặc `B → 8` được thử tại vị trí yêu cầu chữ số.

## Ví dụ tính tay

Xét ảnh xám $3\times3$ và kernel phẳng $3\times3$ với chế độ lặp mép.

$$
I=
\begin{bmatrix}
1&2&1\\
2&9&2\\
1&2&1
\end{bmatrix}.
$$

Tại tâm, erosion cho $\min(1,2,1,2,9,2,1,2,1)=1$. Dilation cho $\max(1,2,1,2,9,2,1,2,1)=9$. Mọi lân cận trong ví dụ này chứa tâm có giá trị 9 và ít nhất một điểm giá trị 1. Do đó erosion và opening đều là ma trận toàn 1, dilation và closing đều là ma trận toàn 9. White top-hat bằng

$$
I-(I\circ B)=
\begin{bmatrix}
0&1&0\\
1&8&1\\
0&1&0
\end{bmatrix}.
$$

Với ảnh sọc có ba hàng giống nhau `[10, 20, 30]`, Sobel tại tâm là $(1+2+1)\cdot30-(1+2+1)\cdot10=80$. Phản chiếu khiến mỗi điểm ở hai mép có hai lân cận ngang bằng nhau, nên đáp ứng ở mép bằng 0. Cả ba hàng kết quả là `[0, 80, 0]`.

Hai ma trận đầu vào và kết quả kỳ vọng được mã hóa trong `check_theory.py`. Chạy kiểm chứng từ thư mục dự án bằng Python trong môi trường ảo đã cài phụ thuộc.

~~~powershell
.\.venv\Scripts\python.exe check_theory.py --repeats 20
~~~

Script đối chiếu Sobel, erosion, dilation, top-hat và closing với OpenCV trên cùng ảnh xám giả lập $480\times640$ theo cùng quy tắc biên. Với hai đầu ra $A$ và $R$, sai số tối đa là $\max|A-R|$ và MSE là $\frac{1}{HW}\sum_{x,y}(A_{xy}-R_{xy})^2$. Kết quả in phiên bản thư viện, kích thước ảnh, số lần lặp và thời gian trung vị theo mili giây của từng cách cài đặt, sau một lần chạy làm nóng. Dùng thời gian đo trên máy thực nghiệm khi trình bày báo cáo.

## Độ đo thực nghiệm

Giao trên hợp $\operatorname{IoU}(P,G)=\frac{|P\cap G|}{|P\cup G|}$ so sánh khung dự đoán $P$ với nhãn $G$. Bộ đánh giá định vị lấy ngưỡng 0,5. Đánh giá toàn luồng yêu cầu khung đạt ngưỡng và chuỗi dự đoán trùng chuỗi chuẩn để tính một biển đọc đúng. CER là tổng số phép sửa Levenshtein chia tổng số ký tự chuẩn. Một ảnh bị bỏ sót vùng biển được chấm như dự đoán chuỗi rỗng.

## Tài liệu tham khảo

- OpenCV trình bày Sobel và xử lý biên. [Sobel Derivatives](https://docs.opencv.org/4.x/d2/d2c/tutorial_sobel_derivatives.html)
- OpenCV mô tả min/max trên lân cận, opening, closing và top-hat. [Morphological Transformations](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html)
- OpenCV mô tả ngưỡng nhị phân, ngưỡng thích nghi và Otsu. [Image Thresholding](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html)
- OpenCV mô tả Hough cho đường thẳng và đoạn thẳng. [Hough Line Transform](https://docs.opencv.org/4.x/d9/db0/tutorial_hough_lines.html)
- Dalal và Triggs trình bày gradient histogram theo cell và chuẩn hóa theo block. OpenCV ghi cách cấu hình descriptor. [Bài báo HOG](https://doi.org/10.1109/CVPR.2005.177) · [HOGDescriptor](https://docs.opencv.org/4.x/d5/d33/structcv_1_1HOGDescriptor.html)
