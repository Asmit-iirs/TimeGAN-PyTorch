"""Time-series Generative Adversarial Networks (TimeGAN) Codebase.

Reference: Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar,
"Time-series Generative Adversarial Networks,"
Neural Information Processing Systems (NeurIPS), 2019.

Paper link: https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks

data_loading.py

Functions:
  (0) MinMaxScaler:          Min-Max normalizer
  (1) sine_data_generation:  generate synthetic sine-wave dataset
  (2) real_data_loading:     load and preprocess stock or energy data
"""

import numpy as np


def MinMaxScaler(data):
    """Min-Max normalizer.

    Args:
      - data: raw data (2D numpy array)

    Returns:
      - norm_data: normalized data in [0, 1]
    """
    numerator = data - np.min(data, 0)
    denominator = np.max(data, 0) - np.min(data, 0)
    norm_data = numerator / (denominator + 1e-7)
    return norm_data


def sine_data_generation(no, seq_len, dim):
    """Generate sine-wave time series.

    Args:
      - no:      number of samples
      - seq_len: sequence length
      - dim:     number of features (independent sine waves)

    Returns:
      - data: list of 2D numpy arrays, each (seq_len, dim) in [0, 1]
    """
    data = []
    for i in range(no):
        temp = []
        for k in range(dim):
            freq = np.random.uniform(0, 0.1)
            phase = np.random.uniform(0, 0.1)
            temp_data = [np.sin(freq * j + phase) for j in range(seq_len)]
            temp.append(temp_data)
        temp = np.transpose(np.asarray(temp))
        temp = (temp + 1) * 0.5
        data.append(temp)
    return data


def real_data_loading(data_name, seq_len):
    """Load and preprocess real-world time-series datasets.

    The CSV files should be placed in the ``data/`` subdirectory:
      - data/stock_data.csv  (Google stock data from Yahoo Finance)
      - data/energy_data.csv (Appliances energy prediction dataset from UCI)

    Args:
      - data_name: 'stock' or 'energy'
      - seq_len:   desired sequence length (sliding-window stride = 1)

    Returns:
      - data: list of 2D numpy arrays, each (seq_len, n_features)
    """
    assert data_name in ['stock', 'energy']

    if data_name == 'stock':
        ori_data = np.loadtxt('data/stock_data.csv', delimiter=',', skiprows=1)
    elif data_name == 'energy':
        ori_data = np.loadtxt('data/energy_data.csv', delimiter=',', skiprows=1)

    ori_data = ori_data[::-1]          # flip to chronological order
    ori_data = MinMaxScaler(ori_data)  # normalize to [0, 1]

    temp_data = []
    for i in range(0, len(ori_data) - seq_len):
        _x = ori_data[i:i + seq_len]
        temp_data.append(_x)

    idx = np.random.permutation(len(temp_data))
    data = [temp_data[idx[i]] for i in range(len(temp_data))]
    return data
