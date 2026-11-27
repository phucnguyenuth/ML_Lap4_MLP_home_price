# ML_Lap4_MLP_home_price
Bài tập thực hành 4: Hồi quy Perceptron đa lớp (MLP) – Dự đoán giá nhà

1. Giới thiệu dự án
Dự án này tập trung vào việc dự đoán giá nhà bằng mô hình Multilayer Perceptron (MLP) Regression – mạng nơ-ron Perceptron đa lớp dùng cho bài toán hồi quy.
Mô hình sử dụng các đặc trưng của nhà ở như:
- Diện tích nhà (Square Footage).
- Số lượng phòng ngủ (Number of Bedrooms).
- Vị trí (Location).
Mục tiêu là xây dựng và huấn luyện mô hình mạng nơ-ron để dự đoán giá nhà, sau đó đánh giá hiệu suất bằng cách so sánh với các mô hình hồi quy truyền thống.

2. Bộ dữ liệu
- Tên bộ dữ liệu: Boston Housing Dataset.
- Nguồn: Thư viện Scikit-learn.
- Đặc trưng đầu vào (X): Các thông tin liên quan đến nhà ở.
- Biến mục tiêu (y): Giá nhà.
Bộ dữ liệu được sử dụng để huấn luyện và kiểm tra hiệu quả của các mô hình hồi quy.

3. Công nghệ và thư viện sử dụng
Dự án sử dụng ngôn ngữ Python cùng các thư viện sau:
- pandas: Hỗ trợ xử lý và thao tác dữ liệu.
- numpy: Thực hiện các phép toán và tính toán số học.
- matplotlib: Trực quan hóa dữ liệu và kết quả.
- scikit-learn: Hỗ trợ tải dữ liệu, tiền xử lý và xây dựng các mô hình học máy.
- tensorflow / keras: Xây dựng và huấn luyện mô hình mạng nơ-ron MLP.

4. Quy trình thực hiện
Bước 1: Import các thư viện cần thiết
Nhập các thư viện phục vụ cho việc xử lý dữ liệu, xây dựng mô hình, huấn luyện và đánh giá kết quả.
Bước 2: Tải và tiền xử lý dữ liệu
- Tải bộ dữ liệu Boston Housing.
- Phân chia dữ liệu thành đặc trưng đầu vào (X) và biến mục tiêu (y).
- Chia dữ liệu thành tập huấn luyện và tập kiểm tra theo tỷ lệ 80:20.
- Sử dụng StandardScaler để chuẩn hóa các đặc trưng đầu vào.
Bước 3: Xây dựng mô hình MLP
Xây dựng mạng nơ-ron bằng lớp Sequential với kiến trúc như sau:

Lớp	                      Cấu hình
Lớp đầu vào	            32 neuron, hàm kích hoạt ReLU
Lớp ẩn	                16 neuron, hàm kích hoạt ReLU
Lớp đầu ra	            1 neuron

Cấu hình biên dịch mô hình:
- Optimizer: Adam.
- Loss Function: Mean Squared Error (MSE).
Bước 4: Huấn luyện mô hình
Tiến hành huấn luyện mô hình MLP bằng tập dữ liệu huấn luyện với các tham số:
- Số epochs: 100.
- Batch size: 32.
- Dữ liệu kiểm tra được sử dụng làm dữ liệu validation.
Theo dõi quá trình huấn luyện thông qua các chỉ số đánh giá.
Bước 5: Đánh giá mô hình
Đánh giá mô hình bằng tập dữ liệu kiểm tra.
Các chỉ số đánh giá bao gồm:
- MSE (Mean Squared Error): Sai số bình phương trung bình.
- MAE (Mean Absolute Error): Sai số tuyệt đối trung bình.
Tiến hành dự đoán giá nhà trên tập kiểm tra và trực quan hóa kết quả so sánh giữa giá trị thực tế và giá trị dự đoán.
Bước 6: So sánh các mô hình hồi quy
So sánh hiệu suất của mô hình MLP với các thuật toán hồi quy truyền thống:

1. Linear Regression (Hồi quy tuyến tính).
2. Decision Tree Regression (Hồi quy cây quyết định).
3. Random Forest Regression (Hồi quy rừng ngẫu nhiên).
Tính toán các chỉ số đánh giá cho từng mô hình:
- MSE (Mean Squared Error).
- R² Score (Hệ số xác định).
Phân tích và so sánh kết quả để đánh giá hiệu suất dự đoán của mô hình MLP so với các mô hình còn lại.

5. Kiến trúc mô hình

Mô hình MLP gồm 3 lớp Dense:

model = Sequential([
    Dense(32, activation='relu', input_dim=X_train.shape[1]),
    Dense(16, activation='relu'),
    Dense(1)
])

Biên dịch mô hình:

model.compile(
    optimizer='adam',
    loss='mean_squared_error'
)
6. Kết quả và trực quan hóa
Dự án đánh giá hiệu suất mô hình thông qua các chỉ số:
- Test Loss: Đánh giá sai số của mô hình trên tập kiểm tra.
- MSE: Đo lường trung bình bình phương sai số giữa giá trị dự đoán và giá trị thực tế.
- MAE: Đo lường trung bình giá trị tuyệt đối của sai số dự đoán.
- R² Score: Đánh giá mức độ mô hình giải thích được sự biến thiên của giá nhà.
Sử dụng biểu đồ phân tán (Scatter Plot) để trực quan hóa mối quan hệ giữa giá nhà thực tế và giá nhà dự đoán.
Ngoài ra, tiến hành so sánh kết quả của các mô hình hồi quy để phân tích và đánh giá hiệu suất dự đoán.

7. Hướng dẫn chạy chương trình
Cài đặt thư viện
Chạy lệnh sau để cài đặt các thư viện cần thiết:

pip install numpy pandas matplotlib scikit-learn tensorflow

Các bước thực hiện
1.Tải hoặc sao chép (Clone) repository về máy tính.
2. Mở dự án bằng Jupyter Notebook, Google Colab hoặc Python.
3. Cài đặt các thư viện cần thiết.
4. Chạy lần lượt các đoạn code trong chương trình.
5. Quan sát các chỉ số đánh giá và biểu đồ trực quan hóa kết quả.

8. Kết quả mong đợi
Sau khi hoàn thành bài thực hành, có thể:

- Xây dựng và huấn luyện được mô hình hồi quy MLP.
- Dự đoán giá nhà dựa trên các đặc trưng của nhà ở.
- Đánh giá mô hình bằng các chỉ số MSE và MAE.
- Trực quan hóa kết quả so sánh giữa giá nhà thực tế và giá nhà dự đoán.
- So sánh mô hình MLP với Linear Regression, Decision Tree và Random Forest.
- Phân tích ưu điểm và hạn chế của từng thuật toán hồi quy.

9. Kết luận
Thông qua bài thực hành, dự án minh họa cách áp dụng mạng nơ-ron Perceptron đa lớp (MLP) vào bài toán hồi quy dự đoán giá nhà.

Việc so sánh MLP với các thuật toán học máy truyền thống giúp đánh giá khả năng dự đoán của mạng nơ-ron, đồng thời hiểu rõ hơn về hiệu suất của các mô hình trong bài toán hồi quy.
