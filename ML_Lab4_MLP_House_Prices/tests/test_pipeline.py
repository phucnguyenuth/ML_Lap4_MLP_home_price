import numpy as np
import torch
from src.data_loader import load_and_preprocess_data
from src.mlp_model import HousePriceMLP

def test_data_shapes_and_scaling():
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    assert X_train.shape[1] == 13
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert np.allclose(X_train.mean(axis=0), 0, atol=1e-6)

def test_mlp_architecture_output():
    model = HousePriceMLP(input_dim=13)
    model.eval()
    dummy_input = torch.randn(4, 13)
    with torch.no_grad():
        output = model(dummy_input)
    assert output.shape == (4, 1)
