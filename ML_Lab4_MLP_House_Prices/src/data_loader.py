import os
import joblib
import numpy as np
import pandas as pd
from src.custom_utils import custom_train_test_split, CustomStandardScaler

FEATURE_NAMES = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE",
    "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"
]

def load_and_preprocess_data(
    raw_dir: str = "data/raw",
    processed_dir: str = "data/processed",
    models_dir: str = "models",
    test_size: float = 0.2,
    random_state: int = 42
):
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    raw_csv_path = os.path.join(raw_dir, "boston_housing.csv")

    if os.path.exists(raw_csv_path):
        print(f"[Task 2] Đang nạp dữ liệu từ file cục bộ: {raw_csv_path}")
        df = pd.read_csv(raw_csv_path)
    else:
        print("[Task 2] Đang tải dữ liệu Boston Housing từ nguồn CMU...")
        data_url = "http://lib.stat.cmu.edu/datasets/boston"
        raw_df = pd.read_csv(data_url, sep=r"\s+", skiprows=22, header=None)
        X_raw = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
        y_raw = raw_df.values[1::2, 2]

        df = pd.DataFrame(X_raw, columns=FEATURE_NAMES)
        df["MEDV"] = y_raw
        df.to_csv(raw_csv_path, index=False)

    X = df[FEATURE_NAMES].values
    y = df["MEDV"].values

    # Dùng hàm tự cài đặt thay cho sklearn
    X_train, X_test, y_train, y_test = custom_train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = CustomStandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    scaler_path = os.path.join(models_dir, "scaler.joblib")
    joblib.dump(scaler, scaler_path)

    pd.DataFrame(X_train_scaled, columns=FEATURE_NAMES).to_csv(
        os.path.join(processed_dir, "X_train_scaled.csv"), index=False
    )
    pd.DataFrame(X_test_scaled, columns=FEATURE_NAMES).to_csv(
        os.path.join(processed_dir, "X_test_scaled.csv"), index=False
    )
    pd.Series(y_train, name="MEDV").to_csv(
        os.path.join(processed_dir, "y_train.csv"), index=False
    )
    pd.Series(y_test, name="MEDV").to_csv(
        os.path.join(processed_dir, "y_test.csv"), index=False
    )

    print(f"[Task 2] Hoàn tất! Train shape: {X_train_scaled.shape}, Test shape: {X_test_scaled.shape}")
    return X_train_scaled, X_test_scaled, y_train, y_test
