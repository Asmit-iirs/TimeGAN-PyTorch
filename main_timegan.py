"""Time-series Generative Adversarial Networks (TimeGAN) Codebase.

Reference: Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar,
"Time-series Generative Adversarial Networks,"
Neural Information Processing Systems (NeurIPS), 2019.

Paper link: https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks

main_timegan.py

Pipeline:
  (1) Load / generate data
  (2) Generate synthetic data with TimeGAN
  (3) Evaluate via discriminative score, predictive score, and visualisation

Example usage:
  python main_timegan.py --data_name sine --seq_len 24 --module gru \
      --hidden_dim 24 --num_layer 3 --iteration 50000 --batch_size 128 \
      --metric_iteration 10
"""

from __future__ import absolute_import, division, print_function

import argparse
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from timegan import timegan
from data_loading import real_data_loading, sine_data_generation
from metrics.discriminative_metrics import discriminative_score_metrics
from metrics.predictive_metrics import predictive_score_metrics
from metrics.visualization_metrics import visualization


def main(args):
    # ------------------------------------------------------------------
    # 1. Data loading
    # ------------------------------------------------------------------
    if args.data_name in ['stock', 'energy']:
        ori_data = real_data_loading(args.data_name, args.seq_len)
    elif args.data_name == 'sine':
        no, dim = 10000, 5
        ori_data = sine_data_generation(no, args.seq_len, dim)

    print(f'{args.data_name} dataset is ready.')

    # ------------------------------------------------------------------
    # 2. Synthetic data generation
    # ------------------------------------------------------------------
    parameters = {
        'module':     args.module,
        'hidden_dim': args.hidden_dim,
        'num_layer':  args.num_layer,
        'iterations': args.iteration,
        'batch_size': args.batch_size,
    }

    generated_data = timegan(ori_data, parameters)
    print('Finish Synthetic Data Generation')

    # ------------------------------------------------------------------
    # 3. Performance metrics
    # ------------------------------------------------------------------
    metric_results = {}

    # 3a. Discriminative score
    discriminative_score = [
        discriminative_score_metrics(ori_data, generated_data)
        for _ in range(args.metric_iteration)
    ]
    metric_results['discriminative'] = np.mean(discriminative_score)

    # 3b. Predictive score
    predictive_score = [
        predictive_score_metrics(ori_data, generated_data)
        for _ in range(args.metric_iteration)
    ]
    metric_results['predictive'] = np.mean(predictive_score)

    # 3c. Visualisation
    visualization(ori_data, generated_data, 'pca')
    visualization(ori_data, generated_data, 'tsne')

    print(metric_results)
    return ori_data, generated_data, metric_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--data_name', choices=['sine', 'stock', 'energy'],
        default='stock', type=str)
    parser.add_argument(
        '--seq_len', help='sequence length', default=24, type=int)
    parser.add_argument(
        '--module', choices=['gru', 'lstm', 'lstmLN'],
        default='gru', type=str)
    parser.add_argument('--hidden_dim', default=24,    type=int)
    parser.add_argument('--num_layer',  default=3,     type=int)
    parser.add_argument('--iteration',  default=50000, type=int)
    parser.add_argument('--batch_size', default=128,   type=int)
    parser.add_argument('--metric_iteration', default=10, type=int)

    args = parser.parse_args()
    ori_data, generated_data, metrics = main(args)
