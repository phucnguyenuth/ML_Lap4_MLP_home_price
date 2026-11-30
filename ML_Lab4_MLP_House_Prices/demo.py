import os
import joblib
import pandas as pd
import torch
from src.data_loader import FEATURE_NAMES
from src.mlp_model import HousePriceMLP

def predict_sample_house():
    scaler_path = "models/scaler.joblib"
    model_path = "models/mlp_model.pth"

    if not os.path.exists(scaler_path) or not os.path.exists(model_path):
        print("Lỗi: Chưa tìm thấy mô hình! Hãy chạy 'python run_pipeline.py' trước.")
        return

    scaler = joblib.load(scaler_path)
    model = HousePriceMLP(input_dim=len(FEATURE_NAMES))
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    sample_house = {
        "CRIM": 0.02731, "ZN": 0.0, "INDUS": 7.07, "CHAS": 0.0,
        "NOX": 0.469, "RM": 6.421, "AGE": 78.9, "DIS": 4.9671,
        "RAD": 2.0, "TAX": 242.0, "PTRATIO": 17.8, "B": 396.90, "LSTAT": 9.14
    }

    input_df = pd.DataFrame([sample_house])[FEATURE_NAMES]
    input_scaled = scaler.transform(input_df.values)

    with torch.no_grad():
        input_tensor = torch.tensor(input_scaled, dtype=torch.float32)
        predicted_value = model(input_tensor).item()

    predicted_usd = predicted_value * 1000

    print("\n--- DEMO DỰ ĐOÁN GIÁ NHÀ BẰNG MÔ HÌNH PYTORCH MLP ---")
    for k, v in sample_house.items():
        print(f"  - {k}: {v}")
    print(f"\n=> Giá nhà dự đoán (MEDV): {predicted_value:.2f} ($1000s) ~ ${predicted_usd:,.2f} USD")

if __name__ == "__main__":
    predict_sample_house()
