"""Time-series Generative Adversarial Networks (TimeGAN) Codebase.

Reference: Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar,
"Time-series Generative Adversarial Networks,"
Neural Information Processing Systems (NeurIPS), 2019.

Paper link: https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks

metrics/visualization_metrics.py

PCA and t-SNE visualisation of original vs. synthetic time series.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


def visualization(ori_data, generated_data, analysis):
    """Visualise original and synthetic data using PCA or t-SNE.

    Args:
      - ori_data:       list of 2D numpy arrays (original time series)
      - generated_data: list of 2D numpy arrays (synthetic time series)
      - analysis:       'pca' or 'tsne'
    """
    anal_sample_no = min(1000, len(ori_data))
    idx = np.random.permutation(len(ori_data))[:anal_sample_no]

    ori_data = np.asarray(ori_data)[idx]
    generated_data = np.asarray(generated_data)[idx]

    no, seq_len, dim = ori_data.shape

    # Reduce each sample to a 1-D vector by averaging over features
    prep_data = np.reshape(np.mean(ori_data, axis=2), [anal_sample_no, seq_len])
    prep_data_hat = np.reshape(
        np.mean(generated_data, axis=2), [anal_sample_no, seq_len])

    colors = (["red"] * anal_sample_no) + (["blue"] * anal_sample_no)

    if analysis == 'pca':
        pca = PCA(n_components=2)
        pca.fit(prep_data)
        pca_results = pca.transform(prep_data)
        pca_hat_results = pca.transform(prep_data_hat)

        f, ax = plt.subplots(1)
        plt.scatter(pca_results[:, 0], pca_results[:, 1],
                    c=colors[:anal_sample_no], alpha=0.2, label="Original")
        plt.scatter(pca_hat_results[:, 0], pca_hat_results[:, 1],
                    c=colors[anal_sample_no:], alpha=0.2, label="Synthetic")
        ax.legend()
        plt.title('PCA plot')
        plt.xlabel('x-pca')
        plt.ylabel('y-pca')
        plt.show()

    elif analysis == 'tsne':
        prep_data_final = np.concatenate((prep_data, prep_data_hat), axis=0)
        tsne = TSNE(n_components=2, verbose=1, perplexity=40, n_iter=300)
        tsne_results = tsne.fit_transform(prep_data_final)

        f, ax = plt.subplots(1)
        plt.scatter(tsne_results[:anal_sample_no, 0],
                    tsne_results[:anal_sample_no, 1],
                    c=colors[:anal_sample_no], alpha=0.2, label="Original")
        plt.scatter(tsne_results[anal_sample_no:, 0],
                    tsne_results[anal_sample_no:, 1],
                    c=colors[anal_sample_no:], alpha=0.2, label="Synthetic")
        ax.legend()
        plt.title('t-SNE plot')
        plt.xlabel('x-tsne')
        plt.ylabel('y-tsne')
        plt.show()
