# Practice Exercise 4 – Multilayer Perceptron Regression: Predicting House Prices

## 1. Giới thiệu

Dự án thực hiện bài toán **hồi quy dự đoán giá nhà** bằng mạng nơ-ron Perceptron đa lớp (Multilayer Perceptron – MLP). Đây là nội dung của Practice Exercise 4.

Mục tiêu:
- Đọc và tiền xử lý bộ dữ liệu Boston Housing.
- Xây dựng mô hình MLP bằng **PyTorch**.
- Huấn luyện và đánh giá mô hình bằng các chỉ số hồi quy.
- So sánh MLP với Linear Regression, Decision Tree Regression và Random Forest Regression.
- Trực quan hóa kết quả dự đoán và quá trình huấn luyện.

> Lưu ý: Đề bài minh họa TensorFlow/Keras, nhưng project này triển khai MLP bằng PyTorch. PyTorch vẫn thực hiện cùng kiến trúc MLP và các thành phần học máy tương ứng. Nếu giảng viên yêu cầu bắt buộc TensorFlow/Keras thì cần đổi thư viện; còn nội dung thuật toán hồi quy MLP được triển khai trong project này.

## 2. Bộ dữ liệu

Project sử dụng **Boston Housing Dataset**, hiện được lưu tại `ML_Lab4_MLP_House_Prices/data/raw/boston_housing.csv`.

- Số quan sát: 506 dòng.
- Số đặc trưng đầu vào: 13.
- Biến mục tiêu: `MEDV` – giá trị trung vị của nhà ở theo đơn vị nghìn USD (theo cách biểu diễn của bộ dữ liệu).
- Chia dữ liệu: 80% Train và 20% Test, với `random_state=42` trong hàm chia dữ liệu tự cài đặt.
- Kích thước sau khi chia trong dữ liệu hiện có: 405 mẫu Train và 101 mẫu Test.

13 đặc trưng đầu vào:
`CRIM`, `ZN`, `INDUS`, `CHAS`, `NOX`, `RM`, `AGE`, `DIS`, `RAD`, `TAX`, `PTRATIO`, `B`, `LSTAT`.

Lưu ý về nguồn dữ liệu: code ưu tiên đọc CSV cục bộ. Nếu file CSV không tồn tại, `src/data_loader.py` sẽ thử tải dữ liệu từ địa chỉ CMU được khai báo trong code. Vì vậy README này không mô tả project như đang gọi trực tiếp `sklearn.datasets.load_boston()`.

## 3. Công nghệ và thư viện

- Python: ngôn ngữ lập trình.
- NumPy, Pandas: xử lý dữ liệu.
- Matplotlib: vẽ biểu đồ.
- PyTorch: xây dựng và huấn luyện MLP.
- scikit-learn: các mô hình hồi quy đối chiếu và một số chỉ số đánh giá.
- joblib: lưu scaler và các mô hình hồi quy cơ sở.
- pytest: kiểm thử.

## 4. Quy trình thực hiện theo đề bài

### Task 1 – Import thư viện
Nạp các thư viện cần thiết cho xử lý dữ liệu, xây dựng mô hình, huấn luyện, đánh giá và trực quan hóa.

### Task 2 – Load và tiền xử lý dữ liệu
1. Đọc dữ liệu Boston Housing từ CSV.
2. Tách 13 cột đặc trưng thành `X` và cột `MEDV` thành `y`.
3. Chia Train/Test theo tỷ lệ 80:20.
4. Chuẩn hóa đặc trưng bằng `CustomStandardScaler` theo công thức Z-score:

   `z = (x - mean) / std`

   Bộ chuẩn hóa được fit trên Train, sau đó dùng để biến đổi cả Train và Test.
5. Lưu dữ liệu đã chuẩn hóa trong `data/processed/` và scaler trong `models/scaler.joblib`.

### Task 3 – Xây dựng mô hình MLP
Mô hình `HousePriceMLP` được xây dựng bằng `torch.nn.Sequential`:

| Thành phần | Cấu hình |
|---|---|
| Input | 13 đặc trưng |
| Hidden layer 1 | Linear(13, 32) + ReLU |
| Hidden layer 2 | Linear(32, 16) + ReLU |
| Output | Linear(16, 1), đầu ra tuyến tính |

Đầu ra có một giá trị liên tục, phù hợp với bài toán hồi quy giá nhà.

### Task 4 – Huấn luyện mô hình
- Loss: `torch.nn.MSELoss()`.
- Optimizer: `torch.optim.Adam`, learning rate mặc định `0.001`.
- Epochs: 100.
- Batch size: 32.
- Dữ liệu Train được nạp theo mini-batch bằng `DataLoader`.
- Theo dõi MSE và MAE của Train và phần dữ liệu được code gọi là Validation.
- Lưu trọng số mô hình tại `models/mlp_model.pth`.
- Lưu biểu đồ huấn luyện tại `figures/mlp_training_loss.png`.

**Lưu ý phương pháp:** Trong code hiện tại, `X_test` và `y_test` được dùng để tính chỉ số Validation ở mỗi epoch, sau đó tiếp tục dùng để đánh giá cuối cùng. Đây là cách triển khai hiện tại của project và cũng gần với ví dụ trong PDF, nhưng chưa phải quy trình đánh giá độc lập tối ưu. Khi muốn đánh giá chặt chẽ hơn, nên tách riêng Train/Validation/Test và chỉ dùng Test một lần ở bước cuối.

### Task 5 – Đánh giá mô hình
Mô hình dự đoán trên tập Test. Các chỉ số được tính gồm:
- **MSE**: trung bình bình phương sai số; càng thấp càng tốt.
- **RMSE**: căn bậc hai của MSE; cùng đơn vị với biến mục tiêu.
- **MAE**: trung bình trị tuyệt đối sai số; càng thấp càng tốt.
- **R²**: hệ số xác định; càng gần 1 thường thể hiện mức độ phù hợp càng cao.

Project cũng in một số dự đoán mẫu và lưu biểu đồ Actual vs. Predicted tại `figures/mlp_actual_vs_pred.png`.

### Task 6 – So sánh các mô hình hồi quy
Project huấn luyện và so sánh:
1. Linear Regression.
2. Decision Tree Regression.
3. Random Forest Regression.
4. MLP (PyTorch).

Các mô hình được đánh giá trên cùng tập Test bằng MSE, RMSE, MAE và R². Bảng kết quả được lưu tại `doc/metrics_comparison.csv`; biểu đồ so sánh được lưu tại `figures/model_comparison.png`.

## 5. Kết quả hiện có trong project

Theo file `doc/metrics_comparison.csv` đi kèm project:

| Mô hình | MSE | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Random Forest Regression | 7.4908 | 2.7369 | 2.0430 | 0.8880 |
| MLP (PyTorch) | 9.1618 | 3.0268 | 2.3729 | 0.8630 |
| Decision Tree Regression | 11.3919 | 3.3752 | 2.5564 | 0.8297 |
| Linear Regression | 15.3433 | 3.9170 | 2.9536 | 0.7706 |

Trong kết quả hiện có, Random Forest có MSE thấp nhất và R² cao nhất. MLP đứng thứ hai theo MSE và tốt hơn Linear Regression, Decision Tree trên các chỉ số được báo cáo. Kết quả này không có nghĩa MLP luôn kém Random Forest; đây là kết quả trên lần chạy và cách chia dữ liệu cụ thể của project.

Các số liệu trên là kết quả đã lưu trong bộ project được cung cấp. Nếu chạy lại với môi trường hoặc phiên bản thư viện khác, kết quả có thể thay đổi; hãy cập nhật bảng theo file CSV mới sinh ra.

## 6. Cấu trúc thư mục chính

```text
ML_Lap4_MLP_home_price-main/
├── README.md
└── ML_Lab4_MLP_House_Prices/
    ├── data/
    │   ├── raw/boston_housing.csv
    │   └── processed/
    ├── doc/
    │   ├── analysis_report.md
    │   └── metrics_comparison.csv
    ├── figures/
    ├── models/
    ├── src/
    │   ├── data_loader.py
    │   ├── mlp_model.py
    │   ├── evaluate_mlp.py
    │   ├── compare_models.py
    │   └── custom_utils.py
    ├── tests/
    ├── demo.py
    ├── requirements.txt
    └── run_pipeline.py
```

## 7. Cài đặt và chạy chương trình

Mở Terminal tại thư mục `ML_Lab4_MLP_House_Prices`.

### Bước 1 – Tạo môi trường ảo (khuyến nghị)

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Bước 2 – Cài thư viện

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Bước 3 – Chạy toàn bộ pipeline

```bash
python run_pipeline.py
```

Pipeline lần lượt tải/đọc dữ liệu, tiền xử lý, huấn luyện MLP, đánh giá MLP, huấn luyện các mô hình đối chiếu, lưu bảng số liệu và biểu đồ.

### Bước 4 – Chạy demo dự đoán

```bash
python demo.py
```

Demo sử dụng scaler đã lưu và trọng số `models/mlp_model.pth` để dự đoán cho một mẫu nhà được khai báo sẵn trong `demo.py`.

### Bước 5 – Chạy kiểm thử

```bash
python -m pytest tests -v
```

## 8. Các tệp đầu ra

| Đường dẫn | Nội dung |
|---|---|
| `models/mlp_model.pth` | Trọng số MLP PyTorch |
| `models/scaler.joblib` | Bộ chuẩn hóa đã fit trên Train |
| `models/baseline_models.joblib` | Các mô hình hồi quy đối chiếu |
| `figures/mlp_training_loss.png` | Đường học MSE và MAE |
| `figures/mlp_actual_vs_pred.png` | Giá trị thực tế và dự đoán của MLP |
| `figures/model_comparison.png` | Biểu đồ so sánh mô hình |
| `doc/metrics_comparison.csv` | Bảng chỉ số đánh giá |
| `doc/analysis_report.md` | Báo cáo phân tích kết quả |

## 9. Kết luận

Project đã triển khai các bước chính của Practice Exercise 4: tiền xử lý dữ liệu, xây dựng và huấn luyện MLP Regression, đánh giá dự đoán trên tập Test, trực quan hóa và so sánh với ba mô hình hồi quy truyền thống.

Trong kết quả hiện có, Random Forest đạt kết quả tốt nhất; MLP cho kết quả tốt hơn Linear Regression và Decision Tree theo các chỉ số trong bảng. Hạn chế cần lưu ý là tập Test hiện cũng được dùng để theo dõi Validation trong quá trình huấn luyện. Việc tách riêng Validation sẽ giúp đánh giá mô hình khách quan hơn trong phiên bản cải tiến.
