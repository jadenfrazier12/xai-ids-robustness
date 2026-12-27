import numpy as np
import torch
from sklearn.datasets import fetch_kddcup99
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset


def load_ids_data(sample_size=20000, batch_size=256, seed=42):
    data = fetch_kddcup99(percent10=True, shuffle=True, random_state=seed)
    X_raw, y_raw = data.data[:sample_size], data.target[:sample_size]

    numeric_cols = [i for i in range(X_raw.shape[1]) if i not in (1, 2, 3)]
    X = X_raw[:, numeric_cols].astype(np.float32)
    y = (y_raw != b"normal.").astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_test), torch.tensor(y_test)),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, test_loader, X_train.shape[1]
