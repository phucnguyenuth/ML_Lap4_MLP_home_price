import numpy as np

def custom_train_test_split(X, y, test_size: float = 0.2, random_state: int = 42):
    """Tự cài đặt chia tập Train/Test theo tỷ lệ và seed cố định."""
    rng = np.random.default_rng(random_state)
    n_samples = len(X)
    indices = rng.permutation(n_samples)

    test_count = int(round(n_samples * test_size))
    test_idx = indices[:test_count]
    train_idx = indices[test_count:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


class CustomStandardScaler:
    """Tự cài đặt chuẩn hóa Z-score: z = (x - mean) / std."""
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X: np.ndarray):
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        # Tránh chia cho 0 nếu có cột hằng số
        self.scale_ = np.where(self.scale_ == 0, 1.0, self.scale_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def custom_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Squared Error: (1/n) * sum((y - y_hat)^2)"""
    return float(np.mean((y_true - y_pred) ** 2))


def custom_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error: (1/n) * sum(|y - y_hat|)"""
    return float(np.mean(np.abs(y_true - y_pred)))


def custom_r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of Determination (R^2): 1 - (SS_res / SS_tot)"""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - (ss_res / ss_tot))
