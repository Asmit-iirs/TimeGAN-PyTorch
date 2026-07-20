"""Time-series Generative Adversarial Networks (TimeGAN) Codebase.

Reference: Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar,
"Time-series Generative Adversarial Networks,"
Neural Information Processing Systems (NeurIPS), 2019.

Paper link: https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks

metrics/discriminative_metrics.py

Post-hoc discriminative evaluation:
  - Train a GRU-based binary classifier (original vs. synthetic).
  - Report |accuracy - 0.5|: closer to 0 means harder to distinguish.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score

from utils import train_test_divide, extract_time, batch_generator


class _PosthocDiscriminator(nn.Module):
    """Single-layer GRU classifier that operates on the last hidden state."""

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim,
                          num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        _, h_n = self.gru(x)          # h_n: (1, batch, hidden)
        return self.fc(h_n.squeeze(0))  # (batch, 1)  – raw logits


def discriminative_score_metrics(ori_data, generated_data):
    """Compute the discriminative score between original and synthetic data.

    Args:
      - ori_data:        list of 2D numpy arrays (original time series)
      - generated_data:  list of 2D numpy arrays (synthetic time series)

    Returns:
      - discriminative_score: float in [0, 0.5]; lower is better
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    no, seq_len, dim = np.asarray(ori_data).shape

    ori_time, ori_max_seq_len = extract_time(ori_data)
    generated_time, generated_max_seq_len = extract_time(generated_data)
    max_seq_len = max(ori_max_seq_len, generated_max_seq_len)

    hidden_dim = max(int(dim / 2), 1)
    iterations = 2000
    batch_size = 128

    model = _PosthocDiscriminator(dim, hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.BCEWithLogitsLoss()

    (train_x, train_x_hat,
     test_x, test_x_hat,
     train_t, train_t_hat,
     test_t, test_t_hat) = train_test_divide(
        ori_data, generated_data, ori_time, generated_time)

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------
    model.train()
    for _ in range(iterations):
        X_mb, _ = batch_generator(train_x, train_t, batch_size)
        X_hat_mb, _ = batch_generator(train_x_hat, train_t_hat, batch_size)

        X = torch.tensor(np.array(X_mb), dtype=torch.float32).to(device)
        X_hat = torch.tensor(np.array(X_hat_mb), dtype=torch.float32).to(device)

        optimizer.zero_grad()
        y_real = model(X)                                     # (batch, 1)
        y_fake = model(X_hat)                                 # (batch, 1)
        loss = (criterion(y_real, torch.ones_like(y_real))
                + criterion(y_fake, torch.zeros_like(y_fake)))
        loss.backward()
        optimizer.step()

    # -----------------------------------------------------------------------
    # Evaluation
    # -----------------------------------------------------------------------
    model.eval()
    with torch.no_grad():
        X_test = torch.tensor(np.array(test_x), dtype=torch.float32).to(device)
        X_hat_test = torch.tensor(
            np.array(test_x_hat), dtype=torch.float32).to(device)
        y_pred_real = torch.sigmoid(model(X_test)).cpu().numpy()
        y_pred_fake = torch.sigmoid(model(X_hat_test)).cpu().numpy()

    y_pred_final = np.squeeze(
        np.concatenate((y_pred_real, y_pred_fake), axis=0))
    y_label_final = np.concatenate(
        (np.ones(len(y_pred_real)), np.zeros(len(y_pred_fake))))

    acc = accuracy_score(y_label_final, (y_pred_final > 0.5))
    discriminative_score = np.abs(0.5 - acc)
    return discriminative_score
