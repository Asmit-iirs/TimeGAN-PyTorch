# TimeGAN-PyTorch

PyTorch implementation of **Time-series Generative Adversarial Networks (TimeGAN)**.

**Reference:** Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar,
"Time-series Generative Adversarial Networks,"
Neural Information Processing Systems (NeurIPS), 2019.
[Paper link](https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks)

Original TF1 code: https://github.com/jsyoon0823/TimeGAN

---

## Interactive Notebook

A beginner-friendly Jupyter notebook is available at
[`notebooks/timegan_default_and_custom_data.ipynb`](notebooks/timegan_default_and_custom_data.ipynb).

It covers:
- Running TimeGAN with the built-in sine dataset (no downloads required)
- Loading the stock / energy CSV datasets
- Evaluating generated data with discriminative score, predictive score, and PCA / t-SNE plots
- **Using your own data** — expected format, preprocessing steps, and common pitfalls

Open it from the repo root with:
```bash
jupyter notebook notebooks/timegan_default_and_custom_data.ipynb
```

---

## Requirements

```bash
pip install -r requirements.txt
```

Tested with Python ≥ 3.9 and PyTorch ≥ 2.0. GPU acceleration is used
automatically when a CUDA device is available.

---

## File Structure

| File | Description |
|---|---|
| `timegan.py` | Core PyTorch implementation (5 networks + 3-phase training) |
| `main_timegan.py` | End-to-end pipeline (data → training → evaluation) |
| `data_loading.py` | Sine-wave generator and real-data loader (stock, energy) |
| `utils.py` | Shared helpers: `extract_time`, `batch_generator`, `random_generator`, `train_test_divide` |
| `metrics/discriminative_metrics.py` | Post-hoc GRU discriminator score |
| `metrics/predictive_metrics.py` | Post-hoc GRU one-step-ahead MAE |
| `metrics/visualization_metrics.py` | PCA / t-SNE visualisation |

---

## Data

Place the CSV data files in the `data/` directory before running with
`--data_name stock` or `--data_name energy`:

- `data/stock_data.csv` — Google stock history from [Yahoo Finance](https://finance.yahoo.com/quote/GOOG/history)
- `data/energy_data.csv` — [UCI Appliances Energy Prediction](http://archive.ics.uci.edu/ml/datasets/Appliances+energy+prediction)

The sine-wave dataset (`--data_name sine`) is generated programmatically and
requires no external files.

---

## Usage

```bash
python main_timegan.py \
  --data_name stock \
  --seq_len 24 \
  --module gru \
  --hidden_dim 24 \
  --num_layer 3 \
  --iteration 50000 \
  --batch_size 128 \
  --metric_iteration 10
```

### Arguments

| Argument | Choices / Default | Description |
|---|---|---|
| `--data_name` | `sine` / `stock` / `energy`, default `stock` | Dataset |
| `--seq_len` | int, default `24` | Sequence length |
| `--module` | `gru` / `lstm` / `lstmLN`, default `gru` | RNN cell type |
| `--hidden_dim` | int, default `24` | Hidden units per layer |
| `--num_layer` | int, default `3` | Number of RNN layers |
| `--iteration` | int, default `50000` | Training iterations per phase |
| `--batch_size` | int, default `128` | Mini-batch size |
| `--metric_iteration` | int, default `10` | Evaluation repetitions |

---

## Architecture

TimeGAN uses five RNN components:

1. **Embedder** — maps real data to a latent space
2. **Recovery** — maps latent space back to data space
3. **Generator** — maps random noise to latent space
4. **Supervisor** — models temporal dynamics in latent space
5. **Discriminator** — distinguishes real from synthetic latent sequences

Training proceeds in three phases:

1. **Embedding pre-training** — reconstruct real data through embedder + recovery
2. **Supervised training** — train generator + supervisor on real embeddings
3. **Joint (adversarial) training** — jointly train all components