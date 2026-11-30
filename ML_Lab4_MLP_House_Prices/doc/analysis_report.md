# BÁO CÁO LAB 4: MULTILAYER PERCEPTRON – HOUSE PRICE PREDICTION

## 1. Mục tiêu bài thực hành

Bài thực hành này nhằm tìm hiểu và áp dụng mạng nơ-ron nhân tạo Multilayer Perceptron (MLP) vào bài toán dự đoán giá nhà.

Thông qua bài thực hành, em có thể:
- Tìm hiểu và xử lý bộ dữ liệu Boston Housing.
- Thực hiện chuẩn hóa dữ liệu trước khi huấn luyện mô hình.
- Xây dựng mô hình MLP bằng thư viện TensorFlow/Keras.
- Huấn luyện và đánh giá mô hình dựa trên các chỉ số MSE, RMSE, MAE và R².
- So sánh kết quả MLP với các mô hình hồi quy khác.

## 2. Dataset và tiền xử lý dữ liệu

### 2.1. Giới thiệu bộ dữ liệu

Bài thực hành sử dụng bộ dữ liệu Boston Housing để dự đoán giá nhà dựa trên các đặc trưng liên quan đến khu vực và nhà ở.

Thông tin bộ dữ liệu:
- Số lượng mẫu: 506.
- Số lượng đặc trưng: 13.
- Biến mục tiêu: MEDV (giá trị trung vị của nhà).
- Dữ liệu được chia thành tập huấn luyện và tập kiểm tra theo tỷ lệ 80:20.

### 2.2. Tiền xử lý dữ liệu

Trước khi huấn luyện, dữ liệu được chia thành hai phần:
- Training set: 404 mẫu.
- Testing set: 102 mẫu.

Sau đó, sử dụng StandardScaler để chuẩn hóa các đặc trưng đầu vào. Việc chuẩn hóa giúp các đặc trưng có thang đo phù hợp hơn, hỗ trợ quá trình huấn luyện mô hình MLP.

## 3. Xây dựng và huấn luyện mô hình MLP

### 3.1. Kiến trúc mô hình

Mô hình MLP được xây dựng bằng TensorFlow/Keras với kiến trúc gồm:

| Lớp | Số neuron | Hàm kích hoạt |
|---|---:|---|
| Input | 13 | - |
| Hidden Layer 1 | 32 | ReLU |
| Hidden Layer 2 | 16 | ReLU |
| Output Layer | 1 | Linear |

Tổng số tham số của mô hình là 993.

### 3.2. Cấu hình huấn luyện

Các thông số được sử dụng:
- Optimizer: Adam.
- Loss function: Mean Squared Error (MSE).
- Metrics: Mean Absolute Error (MAE).
- Epochs: 100.
- Batch size: 32.

Mô hình được huấn luyện trên tập Training set và sử dụng tập Testing set để đánh giá khả năng dự đoán.

## 4. Kết quả thực nghiệm

### 4.1. Kết quả đánh giá mô hình MLP

Sau khi huấn luyện, mô hình MLP thu được kết quả:

| Chỉ số | Giá trị |
|---|---:|
| MSE | 12.5589 |
| RMSE | 3.5439 |
| MAE | 2.3860 |
| R² | 0.8287 |

Kết quả cho thấy mô hình MLP đạt R² = 0.8287, nghĩa là mô hình giải thích được khoảng 82.87% mức độ biến thiên của giá nhà trên tập kiểm tra.

### 4.2. So sánh với các mô hình khác

Dựa trên file `metrics_comparison.csv`, kết quả so sánh giữa bốn mô hình như sau:

| Mô hình | MSE | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Random Forest Regression | 7.9127 | 2.8130 | 2.0411 | 0.8921 |
| Decision Tree Regression | 10.4161 | 3.2274 | 2.3941 | 0.8580 |
| MLP (Neural Network) | 12.5589 | 3.5439 | 2.3860 | 0.8287 |
| Linear Regression | 24.2911 | 4.9286 | 3.1891 | 0.6688 |

### 4.3. Nhận xét kết quả

Qua bảng so sánh, em nhận thấy:

- Random Forest Regression đạt kết quả tốt nhất với MSE, RMSE và MAE thấp nhất, đồng thời có R² cao nhất là 0.8921.
- Decision Tree Regression đứng thứ hai với R² đạt 0.8580.
- MLP đạt R² là 0.8287, thấp hơn Random Forest và Decision Tree nhưng vẫn cho kết quả tốt hơn Linear Regression.
- Linear Regression có kết quả thấp nhất trong bốn mô hình với R² là 0.6688.

Nhìn chung, MLP có khả năng học các mối quan hệ phức tạp trong dữ liệu và cho kết quả khá tốt. Tuy nhiên, trong lần thực nghiệm này, Random Forest Regression cho kết quả dự đoán tốt hơn.

### 4.4. Biểu đồ kết quả

Các biểu đồ được tạo trong quá trình thực nghiệm và lưu tại thư mục `figures/`, bao gồm:

- `mlp_actual_vs_pred.png`: So sánh giá trị thực tế và giá trị dự đoán của mô hình MLP.
- `mlp_training_loss.png`: Thể hiện sự thay đổi của hàm mất mát trong quá trình huấn luyện.
- `model_comparison.png`: So sánh kết quả đánh giá giữa các mô hình.

## 5. Chạy thử mô hình

Sau khi huấn luyện, mô hình được lưu tại thư mục `models/` để sử dụng lại.

Khi chạy chương trình `demo.py`, mô hình thực hiện dự đoán giá nhà dựa trên dữ liệu đầu vào mẫu.

Kết quả dự đoán:
- Giá nhà dự đoán: 24.28 (đơn vị 1.000 USD).
- Giá trị tương đương khoảng 24,284.78 USD.

Kết quả này cho thấy mô hình có thể nhận dữ liệu đầu vào và đưa ra giá trị dự đoán.

## 6. Kết luận

Qua bài thực hành, em đã tìm hiểu được cách xây dựng và huấn luyện mô hình Multilayer Perceptron để giải quyết bài toán dự đoán giá nhà.

Em đã thực hiện các bước từ chuẩn bị dữ liệu, chuẩn hóa dữ liệu, xây dựng kiến trúc mạng MLP, huấn luyện mô hình đến đánh giá và so sánh với các thuật toán hồi quy khác.

Kết quả thực nghiệm cho thấy MLP đạt R² là 0.8287 và hoạt động tốt hơn Linear Regression. Tuy nhiên, Random Forest Regression là mô hình có kết quả tốt nhất trong lần so sánh này.

Thông qua bài thực hành, em hiểu rõ hơn về cách ứng dụng mạng nơ-ron nhân tạo vào bài toán hồi quy và biết cách sử dụng các chỉ số đánh giá để lựa chọn mô hình phù hợp.
