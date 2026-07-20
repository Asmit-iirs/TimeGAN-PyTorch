"""Time-series Generative Adversarial Networks (TimeGAN) Codebase.

Reference: Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar,
"Time-series Generative Adversarial Networks,"
Neural Information Processing Systems (NeurIPS), 2019.

Paper link: https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks

utils.py

Utility functions for TimeGAN:
  (1) train_test_divide: divide data into train/test sets
  (2) extract_time: return sequence lengths and max sequence length
  (3) random_generator: generate random noise sequences
  (4) batch_generator: sample a mini-batch from the dataset
"""

import numpy as np


def train_test_divide(data_x, data_x_hat, data_t, data_t_hat, train_rate=0.8):
    """Divide train and test data for both original and generated data.

    Args:
      - data_x:     original data
      - data_x_hat: generated data
      - data_t:     original time information
      - data_t_hat: generated time information
      - train_rate: fraction of data used for training (default 0.8)

    Returns:
      - train_x, train_x_hat, test_x, test_x_hat,
        train_t, train_t_hat, test_t, test_t_hat
    """
    no = len(data_x)
    idx = np.random.permutation(no)
    train_idx = idx[:int(no * train_rate)]
    test_idx = idx[int(no * train_rate):]

    train_x = [data_x[i] for i in train_idx]
    test_x = [data_x[i] for i in test_idx]
    train_t = [data_t[i] for i in train_idx]
    test_t = [data_t[i] for i in test_idx]

    no = len(data_x_hat)
    idx = np.random.permutation(no)
    train_idx = idx[:int(no * train_rate)]
    test_idx = idx[int(no * train_rate):]

    train_x_hat = [data_x_hat[i] for i in train_idx]
    test_x_hat = [data_x_hat[i] for i in test_idx]
    train_t_hat = [data_t_hat[i] for i in train_idx]
    test_t_hat = [data_t_hat[i] for i in test_idx]

    return (train_x, train_x_hat, test_x, test_x_hat,
            train_t, train_t_hat, test_t, test_t_hat)


def extract_time(data):
    """Extract sequence length of each sample and the maximum sequence length.

    Args:
      - data: list of 2D numpy arrays, each with shape (seq_len, dim)

    Returns:
      - time:        list of sequence lengths
      - max_seq_len: maximum sequence length across all samples
    """
    time = []
    max_seq_len = 0
    for i in range(len(data)):
        max_seq_len = max(max_seq_len, len(data[i][:, 0]))
        time.append(len(data[i][:, 0]))
    return time, max_seq_len


def random_generator(batch_size, z_dim, T_mb, max_seq_len):
    """Generate random noise sequences (zero-padded to max_seq_len).

    Args:
      - batch_size:  number of samples
      - z_dim:       dimensionality of the noise
      - T_mb:        list of actual sequence lengths for each sample
      - max_seq_len: maximum sequence length (pad target)

    Returns:
      - Z_mb: list of 2D numpy arrays, each (max_seq_len, z_dim)
    """
    Z_mb = []
    for i in range(batch_size):
        temp = np.zeros([max_seq_len, z_dim])
        temp_Z = np.random.uniform(0.0, 1.0, [T_mb[i], z_dim])
        temp[:T_mb[i], :] = temp_Z
        Z_mb.append(temp)
    return Z_mb


def batch_generator(data, time, batch_size):
    """Sample a random mini-batch from data.

    Args:
      - data:       list of 2D numpy arrays
      - time:       list of sequence lengths
      - batch_size: number of samples to draw

    Returns:
      - X_mb: list of sampled arrays
      - T_mb: list of corresponding sequence lengths
    """
    no = len(data)
    idx = np.random.permutation(no)
    train_idx = idx[:batch_size]
    X_mb = [data[i] for i in train_idx]
    T_mb = [time[i] for i in train_idx]
    return X_mb, T_mb
