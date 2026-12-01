# BÁO CÁO PHÂN TÍCH – PRACTICE EXERCISE 4
## Multilayer Perceptron Regression: Predicting House Prices

## 1. Mục tiêu

Bài thực hành yêu cầu xây dựng mô hình hồi quy MLP để dự đoán giá nhà từ các đặc trưng đầu vào, huấn luyện mô hình, đánh giá kết quả trên tập kiểm tra và so sánh với các mô hình hồi quy khác.

Project này triển khai MLP bằng **PyTorch**. Đây là lựa chọn thư viện khác với ví dụ TensorFlow/Keras trong đề, nhưng mô hình vẫn sử dụng mạng truyền thẳng nhiều lớp (MLP), hàm kích hoạt ReLU ở các lớp ẩn và một đầu ra tuyến tính cho bài toán hồi quy.

## 2. Dữ liệu sử dụng

Project đọc dữ liệu từ `data/raw/boston_housing.csv`.

|      Thuộc tính      |                Giá trị                   |
|----------------------|------------------------------------------|
| Bộ dữ liệu           | Boston Housing                           |
| Số mẫu               | 506                                      |
| Số đặc trưng đầu vào | 13                                       |
| Biến mục tiêu        | `MEDV`                                   |
| Ý nghĩa mục tiêu     | Giá trị trung vị nhà ở, đơn vị nghìn USD |
| Tập Train            | 405 mẫu                                  |
| Tập Test             | 101 mẫu                                  |
| Tỷ lệ chia           | Xấp xỉ 80:20                             |
| Random state         | 42                                       |

Các đặc trưng gồm: `CRIM`, `ZN`, `INDUS`, `CHAS`, `NOX`, `RM`, `AGE`, `DIS`, `RAD`, `TAX`, `PTRATIO`, `B`, `LSTAT`.

Dữ liệu được chia bằng hàm `custom_train_test_split` trong `src/custom_utils.py`. Bộ chuẩn hóa `CustomStandardScaler` tính trung bình và độ lệch chuẩn trên tập Train; sau đó áp dụng các thông số này để chuẩn hóa cả Train và Test. Cách làm này tránh việc dùng thông tin phân phối của tập Test để fit scaler.

## 3. Xây dựng mô hình MLP bằng PyTorch

Kiến trúc trong `src/mlp_model.py`:

|    Lớp   |         Cấu hình          |            Vai trò          |
|----------|---------------------------|-----------------------------|
| Input    | 13 đặc trưng              | Nhận thông tin đầu vào      |
| Hidden 1 | `Linear(13, 32)` + `ReLU` | Học biểu diễn đặc trưng     |
| Hidden 2 | `Linear(32, 16)` + `ReLU` | Học các quan hệ phi tuyến   |
| Output   | `Linear(16, 1)`           | Dự đoán một giá trị giá nhà |

Các cấu hình huấn luyện:
- Hàm mất mát: `nn.MSELoss()`.
- Bộ tối ưu: `torch.optim.Adam`.
- Learning rate: `0.001`.
- Epochs: `100`.
- Batch size: `32`.
- Seed: `42`.
- Thiết bị: CUDA nếu khả dụng, nếu không thì CPU.

## 4. Quy trình huấn luyện và đánh giá

### 4.1. Huấn luyện

Dữ liệu Train được chuyển thành PyTorch Tensor và nạp theo mini-batch bằng `DataLoader`. Ở mỗi batch, mô hình thực hiện dự đoán, tính MSE, lan truyền ngược sai số và cập nhật trọng số bằng Adam.

Trong quá trình huấn luyện, chương trình ghi nhận:
- Train MSE và Train MAE.
- Validation MSE và Validation MAE.

Biểu đồ được lưu tại `figures/mlp_training_loss.png`.

**Lưu ý về cách dùng dữ liệu trong code hiện tại:** `X_test` và `y_test` đang được dùng làm dữ liệu Validation sau mỗi epoch, đồng thời được dùng lại ở bước đánh giá cuối cùng. Do đó, kết quả Test không hoàn toàn độc lập với quá trình theo dõi huấn luyện. Đây là hạn chế phương pháp cần nêu rõ; phiên bản cải tiến nên chia dữ liệu thành Train/Validation/Test riêng biệt.

### 4.2. Các chỉ số đánh giá

- **MSE (Mean Squared Error):** trung bình bình phương sai số dự đoán.
- **RMSE (Root Mean Squared Error):** căn bậc hai của MSE.
- **MAE (Mean Absolute Error):** trung bình trị tuyệt đối sai số.
- **R² (R-squared):** hệ số xác định, phản ánh mức độ mô hình giải thích biến thiên của biến mục tiêu.

Với MSE, RMSE và MAE, giá trị thấp hơn thường tốt hơn. Với R², giá trị cao hơn thường tốt hơn.

Biểu đồ `figures/mlp_actual_vs_pred.png` thể hiện giá trị thực tế so với giá trị dự đoán của MLP. Đường chéo trong biểu đồ là đường dự đoán lý tưởng, nơi giá trị dự đoán bằng giá trị thực tế.

## 5. Kết quả so sánh các mô hình

Bảng dưới đây được lấy từ `doc/metrics_comparison.csv` có sẵn trong project đã gửi:

|         Mô hình          |   MSE   | RMSE   | MAE    | R²---- |
|--------------------------|--------:|-------:|-------:|-------:|
| Random Forest Regression | 7.4908  | 2.7369 | 2.0430 | 0.8880 |
| MLP (PyTorch)            | 9.1618  | 3.0268 | 2.3729 | 0.8630 |
| Decision Tree Regression | 11.3919 | 3.3752 | 2.5564 | 0.8297 |
| Linear Regression        | 15.3433 | 3.9170 | 2.9536 | 0.7706 |

Biểu đồ so sánh được lưu tại `figures/model_comparison.png`.

## 6. Phân tích kết quả

### 6.1. Random Forest Regression

Random Forest có MSE thấp nhất (7.4908), RMSE thấp nhất (2.7369), MAE thấp nhất (2.0430) và R² cao nhất (0.8880) trong bảng kết quả. Vì vậy, đây là mô hình có hiệu suất tốt nhất trong lần thực nghiệm được lưu lại.

### 6.2. MLP (PyTorch)

MLP đạt MSE = 9.1618, RMSE = 3.0268, MAE = 2.3729 và R² = 0.8630. Kết quả MLP tốt hơn Linear Regression và Decision Tree Regression theo cả bốn chỉ số trong bảng, nhưng thấp hơn Random Forest.

Kiến trúc hai lớp ẩn với ReLU cho phép mạng học các quan hệ phi tuyến giữa 13 đặc trưng đầu vào và giá trị MEDV. Tuy nhiên, kết quả của một lần chạy không đủ để kết luận MLP luôn tốt hơn hoặc kém hơn các thuật toán khác trong mọi cách chia dữ liệu.

### 6.3. Decision Tree Regression

Decision Tree đạt MSE = 11.3919 và R² = 0.8297. Trong lần thực nghiệm này, kết quả thấp hơn MLP và Random Forest. Cây quyết định đơn lẻ có thể nhạy với cách chia dữ liệu và cấu hình cây; tuy nhiên, cần kiểm tra thêm trên các lần chia hoặc cross-validation nếu muốn kết luận chắc chắn về overfitting.

### 6.4. Linear Regression

Linear Regression có MSE = 15.3433 và R² = 0.7706, là kết quả thấp nhất trong bốn mô hình theo các chỉ số được báo cáo. Mô hình tuyến tính là một mốc đối chiếu cơ bản; nó có thể không mô tả đầy đủ các quan hệ phi tuyến trong dữ liệu.

## 7. Nhận xét chung

Theo kết quả hiện có:
1. Random Forest Regression đứng đầu theo MSE, RMSE, MAE và R².
2. MLP (PyTorch) đứng thứ hai và cho kết quả tốt hơn hai mô hình Linear Regression và Decision Tree Regression trong lần chạy này.
3. Linear Regression có sai số lớn nhất trong bảng.
4. Cần thận trọng khi diễn giải kết quả vì tập Test hiện được dùng làm Validation trong từng epoch.

## 8. Hạn chế và hướng cải tiến

- Tách riêng Train, Validation và Test; chỉ sử dụng Test ở bước đánh giá cuối cùng.
- Có thể dùng cross-validation để đánh giá ổn định hơn các mô hình đối chiếu.
- Thử nhiều seed hoặc cấu hình siêu tham số để xem độ ổn định của MLP.
- Khi chạy lại project, cập nhật bảng số liệu và các nhận xét theo `metrics_comparison.csv` mới sinh ra.

## 9. Kết luận

Project đã thực hiện các nội dung chính của Practice Exercise 4: nạp và tiền xử lý Boston Housing Dataset, xây dựng MLP Regression, huấn luyện bằng Adam với hàm mất mát MSE, theo dõi MSE/MAE, dự đoán trên tập kiểm tra và so sánh với Linear Regression, Decision Tree Regression, Random Forest Regression.

Với số liệu hiện có, Random Forest là mô hình tốt nhất trong lần thực nghiệm; MLP là mô hình xếp thứ hai và vượt hai mô hình Linear Regression và Decision Tree theo các chỉ số được báo cáo. Việc tách riêng tập Validation khỏi Test là cải tiến quan trọng để tăng tính khách quan cho đánh giá trong lần thực hiện tiếp theo.
