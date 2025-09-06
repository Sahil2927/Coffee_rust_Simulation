import numpy as np
from sklearn.preprocessing import MinMaxScaler
import torch

def prepare_data(Ts, Ti, S):
    """Prepares training input/output and applies MinMax scaling."""
    X = np.column_stack((Ts[:-1], Ti[:-1], S[:-1]))
    y = np.column_stack((Ts[1:], Ti[1:], S[1:]))

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    y_scaled = scaler.transform(y)

    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y_scaled, dtype=torch.float32)

    return X_tensor, y_tensor, scaler