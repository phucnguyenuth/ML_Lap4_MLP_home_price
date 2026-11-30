import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

class HousePriceMLP(nn.Module):
    """
    Task 3: Kiến trúc Multilayer Perceptron (MLP) bằng PyTorch cho bài toán hồi quy.
    """
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)  # Đầu ra tuyến tính (Linear)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def train_mlp_model(
    X_train_scaled,
    y_train,
    X_test_scaled,
    y_test,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 0.001,
    models_dir: str = "models",
    figures_dir: str = "figures"
):
    """
    Task 4: Huấn luyện mô hình MLP bằng PyTorch, lưu state_dict và vẽ biểu đồ quá trình học.
    """
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Chuyển dữ liệu NumPy sang PyTorch Tensor (float32)
    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(device)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size,
        shuffle=True
    )

    print(f"\n[Task 3] Đang khởi tạo mô hình PyTorch MLP trên thiết bị: {device}...")
    model = HousePriceMLP(input_dim=X_train_scaled.shape[1]).to(device)
    print(model)

    criterion = nn.MSELoss()
    mae_metric = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"loss": [], "val_loss": [], "mae": [], "val_mae": []}

    print(f"\n[Task 4] Đang huấn luyện mô hình ({epochs} epochs, batch_size={batch_size})...")
    for epoch in range(epochs):
        model.train()
        running_mse, running_mae, total_samples = 0.0, 0.0, 0

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            preds = model(batch_X)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()

            batch_len = batch_X.size(0)
            running_mse += loss.item() * batch_len
            running_mae += mae_metric(preds, batch_y).item() * batch_len
            total_samples += batch_len

        train_mse = running_mse / total_samples
        train_mae = running_mae / total_samples

        # Đánh giá trên tập Validation (Test) sau mỗi epoch
        model.eval()
        with torch.no_grad():
            val_preds = model(X_test_t)
            val_mse = criterion(val_preds, y_test_t).item()
            val_mae = mae_metric(val_preds, y_test_t).item()

        history["loss"].append(train_mse)
        history["val_loss"].append(val_mse)
        history["mae"].append(train_mae)
        history["val_mae"].append(val_mae)

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(
                f"Epoch [{epoch+1:3d}/{epochs}] - "
                f"Train MSE: {train_mse:.4f}, Val MSE: {val_mse:.4f} | "
                f"Train MAE: {train_mae:.4f}, Val MAE: {val_mae:.4f}"
            )

    # Lưu trọng số mô hình PyTorch
    model_path = os.path.join(models_dir, "mlp_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"[Task 4] Đã lưu trọng số mô hình PyTorch tại: {model_path}")

    # Vẽ biểu đồ Loss (MSE) và MAE
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(history["loss"], label="Train Loss (MSE)", color="royalblue")
    axes[0].plot(history["val_loss"], label="Validation Loss (MSE)", color="darkorange")
    axes[0].set_title("PyTorch MLP Training vs Validation MSE")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Mean Squared Error")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.6)

    axes[1].plot(history["mae"], label="Train MAE", color="royalblue")
    axes[1].plot(history["val_mae"], label="Validation MAE", color="darkorange")
    axes[1].set_title("PyTorch MLP Training vs Validation MAE")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("Mean Absolute Error")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    loss_fig_path = os.path.join(figures_dir, "mlp_training_loss.png")
    plt.savefig(loss_fig_path, dpi=300)
    plt.close()
    print(f"[Task 4] Đã lưu biểu đồ quá trình học tại: {loss_fig_path}")

    return model, history
