"""Time-series Generative Adversarial Networks (TimeGAN) Codebase.

Reference: Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar,
"Time-series Generative Adversarial Networks,"
Neural Information Processing Systems (NeurIPS), 2019.

Paper link: https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks

metrics/predictive_metrics.py

Post-hoc predictive evaluation:
  - Train a GRU on **synthetic** data to predict one-step-ahead (last feature).
  - Evaluate mean absolute error on **original** data.
  - Lower MAE means better temporal dynamics.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error

from utils import extract_time


class _PosthocPredictor(nn.Module):
    """Single-layer GRU that predicts one step ahead of the last feature."""

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim,
                          num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.gru(x)              # (batch, seq-1, hidden)
        return torch.sigmoid(self.fc(out))  # (batch, seq-1, 1)


def predictive_score_metrics(ori_data, generated_data):
    """Compute the predictive score (MAE) for one-step-ahead prediction.

    The model is trained on synthetic data and evaluated on original data.

    Args:
      - ori_data:       list of 2D numpy arrays (original time series)
      - generated_data: list of 2D numpy arrays (synthetic time series)

    Returns:
      - predictive_score: float; lower is better
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    no, seq_len, dim = np.asarray(ori_data).shape

    ori_time, ori_max_seq_len = extract_time(ori_data)
    generated_time, generated_max_seq_len = extract_time(generated_data)

    hidden_dim = max(int(dim / 2), 1)
    iterations = 5000
    batch_size = 128

    model = _PosthocPredictor(dim - 1, hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.L1Loss()

    # -----------------------------------------------------------------------
    # Train on SYNTHETIC data
    # -----------------------------------------------------------------------
    model.train()
    for _ in range(iterations):
        idx = np.random.permutation(len(generated_data))[:batch_size]
        X_mb = [generated_data[i][:-1, :(dim - 1)] for i in idx]
        T_mb = [generated_time[i] - 1 for i in idx]
        Y_mb = [
            np.reshape(generated_data[i][1:, (dim - 1)],
                       [len(generated_data[i][1:, (dim - 1)]), 1])
            for i in idx
        ]

        X = torch.tensor(np.array(X_mb), dtype=torch.float32).to(device)
        Y = torch.tensor(np.array(Y_mb), dtype=torch.float32).to(device)

        optimizer.zero_grad()
        Y_pred = model(X)                   # (batch, seq-1, 1)
        loss = criterion(Y_pred, Y)
        loss.backward()
        optimizer.step()

    # -----------------------------------------------------------------------
    # Evaluate on ORIGINAL data
    # -----------------------------------------------------------------------
    model.eval()
    idx = np.random.permutation(no)[:no]
    X_mb = [ori_data[i][:-1, :(dim - 1)] for i in idx]
    T_mb = [ori_time[i] - 1 for i in idx]
    Y_mb = [
        np.reshape(ori_data[i][1:, (dim - 1)],
                   [len(ori_data[i][1:, (dim - 1)]), 1])
        for i in idx
    ]

    X = torch.tensor(np.array(X_mb), dtype=torch.float32).to(device)
    with torch.no_grad():
        Y_pred = model(X).cpu().numpy()       # (no, seq-1, 1)

    mae = sum(
        mean_absolute_error(Y_mb[i], Y_pred[i, :, :])
        for i in range(no)
    ) / no

    return mae
