"""Time-series Generative Adversarial Networks (TimeGAN) Codebase.

Reference: Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar,
"Time-series Generative Adversarial Networks,"
Neural Information Processing Systems (NeurIPS), 2019.

Paper link: https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks

timegan.py

PyTorch implementation of TimeGAN.  The five-component architecture
(Embedder, Recovery, Generator, Supervisor, Discriminator) and the
three-phase training procedure are kept faithful to the original paper.
"""

import numpy as np
import torch
import torch.nn as nn

from utils import extract_time, random_generator, batch_generator


# ---------------------------------------------------------------------------
# Helper: build a multi-layer RNN module
# ---------------------------------------------------------------------------

def _build_rnn(module_name, input_size, hidden_size, num_layers):
    """Return a batch-first RNN module of the requested type.

    Args:
      - module_name: 'gru', 'lstm', or 'lstmLN'
      - input_size:  number of input features
      - hidden_size: number of hidden units per layer
      - num_layers:  number of stacked RNN layers

    Returns:
      - an nn.Module with the signature forward(x) -> (outputs, hidden)
    """
    assert module_name in ('gru', 'lstm', 'lstmLN'), \
        f"Unknown module '{module_name}'. Choose from: gru, lstm, lstmLN"

    if module_name == 'gru':
        return nn.GRU(input_size=input_size, hidden_size=hidden_size,
                      num_layers=num_layers, batch_first=True)
    if module_name == 'lstm':
        return nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                       num_layers=num_layers, batch_first=True)
    # lstmLN: LSTM with layer normalisation on hidden and cell states
    return _LayerNormLSTM(input_size=input_size, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True)


class _LayerNormLSTM(nn.Module):
    """Multi-layer LSTM with layer normalisation on h and c at every step."""

    def __init__(self, input_size, hidden_size, num_layers=1, batch_first=True):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = batch_first

        self.cells = nn.ModuleList()
        for i in range(num_layers):
            in_size = input_size if i == 0 else hidden_size
            self.cells.append(nn.LSTMCell(in_size, hidden_size))

        self.ln_h = nn.ModuleList(
            [nn.LayerNorm(hidden_size) for _ in range(num_layers)])
        self.ln_c = nn.ModuleList(
            [nn.LayerNorm(hidden_size) for _ in range(num_layers)])

    def forward(self, x, hidden=None):
        if self.batch_first:
            x = x.transpose(0, 1)          # (seq, batch, input)
        seq_len, batch_size, _ = x.shape

        if hidden is None:
            dev = x.device
            h = [torch.zeros(batch_size, self.hidden_size, device=dev)
                 for _ in range(self.num_layers)]
            c = [torch.zeros(batch_size, self.hidden_size, device=dev)
                 for _ in range(self.num_layers)]
        else:
            h = [hidden[0][i] for i in range(self.num_layers)]
            c = [hidden[1][i] for i in range(self.num_layers)]

        outputs = []
        for t in range(seq_len):
            inp = x[t]
            for i, cell in enumerate(self.cells):
                h[i], c[i] = cell(inp, (h[i], c[i]))
                h[i] = self.ln_h[i](h[i])
                c[i] = self.ln_c[i](c[i])
                inp = h[i]
            outputs.append(h[-1].unsqueeze(0))

        outputs = torch.cat(outputs, dim=0)           # (seq, batch, hidden)
        if self.batch_first:
            outputs = outputs.transpose(0, 1)         # (batch, seq, hidden)

        h_n = torch.stack(h, dim=0)                   # (num_layers, batch, hidden)
        c_n = torch.stack(c, dim=0)
        return outputs, (h_n, c_n)


# ---------------------------------------------------------------------------
# Five-component network architecture
# ---------------------------------------------------------------------------

class _RNNNet(nn.Module):
    """Shared skeleton: stacked RNN + linear projection."""

    def __init__(self, input_size, hidden_size, output_size,
                 num_layers, module_name, activation=None):
        super().__init__()
        self.rnn = _build_rnn(module_name, input_size, hidden_size, num_layers)
        self.fc = nn.Linear(hidden_size, output_size)
        self.activation = activation

    def forward(self, x):
        out, _ = self.rnn(x)           # (batch, seq, hidden)
        out = self.fc(out)
        if self.activation is not None:
            out = self.activation(out)
        return out


def _Embedder(input_dim, hidden_dim, num_layers, module_name):
    """Embedding network: original feature space → latent space."""
    return _RNNNet(input_dim, hidden_dim, hidden_dim,
                   num_layers, module_name, activation=torch.sigmoid)


def _Recovery(hidden_dim, output_dim, num_layers, module_name):
    """Recovery network: latent space → original feature space."""
    return _RNNNet(hidden_dim, hidden_dim, output_dim,
                   num_layers, module_name, activation=torch.sigmoid)


def _Generator(z_dim, hidden_dim, num_layers, module_name):
    """Generator: random noise → latent space."""
    return _RNNNet(z_dim, hidden_dim, hidden_dim,
                   num_layers, module_name, activation=torch.sigmoid)


def _Supervisor(hidden_dim, num_layers, module_name):
    """Supervisor: predict next latent step (uses num_layers - 1 layers)."""
    return _RNNNet(hidden_dim, hidden_dim, hidden_dim,
                   max(num_layers - 1, 1), module_name, activation=torch.sigmoid)


def _Discriminator(hidden_dim, num_layers, module_name):
    """Discriminator: classify real vs. synthetic latent sequences (logits)."""
    return _RNNNet(hidden_dim, hidden_dim, 1,
                   num_layers, module_name, activation=None)


# ---------------------------------------------------------------------------
# Main TimeGAN function
# ---------------------------------------------------------------------------

def timegan(ori_data, parameters):
    """TimeGAN: train on original time series and return synthetic data.

    Args:
      - ori_data:   list of 2D numpy arrays, each (seq_len, dim)
      - parameters: dict with keys
            module     – RNN cell type: 'gru', 'lstm', or 'lstmLN'
            hidden_dim – number of hidden units
            num_layer  – number of RNN layers
            iterations – training iterations per phase
            batch_size – mini-batch size

    Returns:
      - generated_data: list of 2D numpy arrays with synthetic time series
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # -----------------------------------------------------------------------
    # Data preparation
    # -----------------------------------------------------------------------
    no, seq_len, dim = np.asarray(ori_data).shape
    ori_time, max_seq_len = extract_time(ori_data)

    def _min_max_scaler(data):
        min_val = np.min(np.min(data, axis=0), axis=0)
        data = data - min_val
        max_val = np.max(np.max(data, axis=0), axis=0)
        norm_data = data / (max_val + 1e-7)
        return norm_data, min_val, max_val

    ori_data, min_val, max_val = _min_max_scaler(ori_data)

    # -----------------------------------------------------------------------
    # Hyper-parameters
    # -----------------------------------------------------------------------
    hidden_dim = parameters['hidden_dim']
    num_layers = parameters['num_layer']
    iterations = parameters['iterations']
    batch_size = parameters['batch_size']
    module_name = parameters['module']
    z_dim = dim
    gamma = 1

    # -----------------------------------------------------------------------
    # Build networks
    # -----------------------------------------------------------------------
    embedder = _Embedder(dim, hidden_dim, num_layers, module_name).to(device)
    recovery = _Recovery(hidden_dim, dim, num_layers, module_name).to(device)
    generator = _Generator(z_dim, hidden_dim, num_layers, module_name).to(device)
    supervisor = _Supervisor(hidden_dim, num_layers, module_name).to(device)
    discriminator = _Discriminator(hidden_dim, num_layers, module_name).to(device)

    # -----------------------------------------------------------------------
    # Optimisers (one per solver in the original code)
    # -----------------------------------------------------------------------
    e0_optimizer = torch.optim.Adam(
        list(embedder.parameters()) + list(recovery.parameters()))
    e_optimizer = torch.optim.Adam(
        list(embedder.parameters()) + list(recovery.parameters()))
    g_optimizer = torch.optim.Adam(
        list(generator.parameters()) + list(supervisor.parameters()))
    gs_optimizer = torch.optim.Adam(
        list(generator.parameters()) + list(supervisor.parameters()))
    d_optimizer = torch.optim.Adam(discriminator.parameters())

    bce_loss = nn.BCEWithLogitsLoss()
    mse_loss = nn.MSELoss()

    def _to_tensor(x_mb):
        return torch.tensor(np.array(x_mb), dtype=torch.float32).to(device)

    # -----------------------------------------------------------------------
    # Phase 1 – Embedding network pre-training
    # -----------------------------------------------------------------------
    print('Start Embedding Network Training')

    for itt in range(iterations):
        X_mb, T_mb = batch_generator(ori_data, ori_time, batch_size)
        X = _to_tensor(X_mb)

        e0_optimizer.zero_grad()
        H = embedder(X)
        X_tilde = recovery(H)
        E_loss_T0 = mse_loss(X, X_tilde)
        E_loss0 = 10.0 * torch.sqrt(E_loss_T0)
        E_loss0.backward()
        e0_optimizer.step()

        if itt % 1000 == 0:
            print(f'step: {itt}/{iterations}, '
                  f'e_loss: {np.round(torch.sqrt(E_loss_T0).item(), 4)}')

    print('Finish Embedding Network Training')

    # -----------------------------------------------------------------------
    # Phase 2 – Supervised loss only
    # -----------------------------------------------------------------------
    print('Start Training with Supervised Loss Only')

    for itt in range(iterations):
        X_mb, T_mb = batch_generator(ori_data, ori_time, batch_size)
        Z_mb = random_generator(batch_size, z_dim, T_mb, max_seq_len)
        X = _to_tensor(X_mb)
        Z = _to_tensor(Z_mb)

        gs_optimizer.zero_grad()

        # Embedder is fixed; only generator and supervisor are trained.
        with torch.no_grad():
            H = embedder(X)
        E_hat = generator(Z)
        H_hat_supervise = supervisor(E_hat)
        G_loss_S = mse_loss(H[:, 1:, :], H_hat_supervise[:, :-1, :])
        G_loss_S.backward()
        gs_optimizer.step()

        if itt % 1000 == 0:
            print(f'step: {itt}/{iterations}, '
                  f's_loss: {np.round(torch.sqrt(G_loss_S).item(), 4)}')

    print('Finish Training with Supervised Loss Only')

    # -----------------------------------------------------------------------
    # Phase 3 – Joint training
    # -----------------------------------------------------------------------
    print('Start Joint Training')

    step_d_loss = 0.0

    for itt in range(iterations):

        # --- Generator + Embedder update (repeated twice) ------------------
        for _ in range(2):
            X_mb, T_mb = batch_generator(ori_data, ori_time, batch_size)
            Z_mb = random_generator(batch_size, z_dim, T_mb, max_seq_len)
            X = _to_tensor(X_mb)
            Z = _to_tensor(Z_mb)

            # -- G_solver equivalent (update generator + supervisor) --------
            g_optimizer.zero_grad()

            with torch.no_grad():
                H = embedder(X)              # fixed real embeddings
            E_hat = generator(Z)
            H_hat = supervisor(E_hat)
            H_hat_supervise = supervisor(H)  # supervisor on real embeddings
            X_hat = recovery(H_hat)          # recovery is not updated here

            # Temporarily freeze discriminator params for efficiency
            for p in discriminator.parameters():
                p.requires_grad_(False)
            Y_fake = discriminator(H_hat)
            Y_fake_e = discriminator(E_hat)
            for p in discriminator.parameters():
                p.requires_grad_(True)

            G_loss_U = bce_loss(Y_fake, torch.ones_like(Y_fake))
            G_loss_U_e = bce_loss(Y_fake_e, torch.ones_like(Y_fake_e))
            G_loss_S = mse_loss(H[:, 1:, :], H_hat_supervise[:, :-1, :])
            G_loss_V1 = torch.mean(
                torch.abs(
                    torch.sqrt(X_hat.var(dim=0, unbiased=False) + 1e-6) -
                    torch.sqrt(X.var(dim=0, unbiased=False) + 1e-6)
                )
            )
            G_loss_V2 = torch.mean(
                torch.abs(X_hat.mean(dim=0) - X.mean(dim=0))
            )
            G_loss_V = G_loss_V1 + G_loss_V2
            G_loss = (G_loss_U
                      + gamma * G_loss_U_e
                      + 100.0 * torch.sqrt(G_loss_S)
                      + 100.0 * G_loss_V)
            G_loss.backward()
            g_optimizer.step()

            # -- E_solver equivalent (update embedder + recovery) -----------
            e_optimizer.zero_grad()

            H = embedder(X)
            X_tilde = recovery(H)
            H_hat_supervise = supervisor(H)

            E_loss_T0 = mse_loss(X, X_tilde)
            G_loss_S_e = mse_loss(H[:, 1:, :], H_hat_supervise[:, :-1, :])
            E_loss = 10.0 * torch.sqrt(E_loss_T0) + 0.1 * G_loss_S_e
            E_loss.backward()
            e_optimizer.step()

        # --- Conditional discriminator update --------------------------------
        X_mb, T_mb = batch_generator(ori_data, ori_time, batch_size)
        Z_mb = random_generator(batch_size, z_dim, T_mb, max_seq_len)
        X = _to_tensor(X_mb)
        Z = _to_tensor(Z_mb)

        with torch.no_grad():
            H = embedder(X)
            E_hat = generator(Z)
            H_hat = supervisor(E_hat)
            Y_real = discriminator(H)
            Y_fake = discriminator(H_hat)
            Y_fake_e = discriminator(E_hat)
            D_loss_real = bce_loss(Y_real, torch.ones_like(Y_real))
            D_loss_fake = bce_loss(Y_fake, torch.zeros_like(Y_fake))
            D_loss_fake_e = bce_loss(Y_fake_e, torch.zeros_like(Y_fake_e))
            check_d_loss = (D_loss_real + D_loss_fake
                            + gamma * D_loss_fake_e).item()

        if check_d_loss > 0.15:
            d_optimizer.zero_grad()
            # Detach inputs so that only discriminator params are updated
            H = embedder(X).detach()
            E_hat = generator(Z).detach()
            H_hat = supervisor(E_hat).detach()
            Y_real = discriminator(H)
            Y_fake = discriminator(H_hat)
            Y_fake_e = discriminator(E_hat)
            D_loss_real = bce_loss(Y_real, torch.ones_like(Y_real))
            D_loss_fake = bce_loss(Y_fake, torch.zeros_like(Y_fake))
            D_loss_fake_e = bce_loss(Y_fake_e, torch.zeros_like(Y_fake_e))
            d_loss_tensor = (D_loss_real + D_loss_fake
                             + gamma * D_loss_fake_e)
            d_loss_tensor.backward()
            d_optimizer.step()
            step_d_loss = d_loss_tensor.item()

        if itt % 1000 == 0:
            print(
                f'step: {itt}/{iterations}, '
                f'd_loss: {np.round(step_d_loss, 4)}, '
                f'g_loss_u: {np.round(G_loss_U.item(), 4)}, '
                f'g_loss_s: {np.round(torch.sqrt(G_loss_S).item(), 4)}, '
                f'g_loss_v: {np.round(G_loss_V.item(), 4)}, '
                f'e_loss_t0: {np.round(torch.sqrt(E_loss_T0).item(), 4)}'
            )

    print('Finish Joint Training')

    # -----------------------------------------------------------------------
    # Synthetic data generation
    # -----------------------------------------------------------------------
    embedder.eval()
    recovery.eval()
    generator.eval()
    supervisor.eval()

    Z_mb = random_generator(no, z_dim, ori_time, max_seq_len)
    Z = _to_tensor(Z_mb)

    with torch.no_grad():
        E_hat = generator(Z)
        H_hat = supervisor(E_hat)
        generated_data_curr = recovery(H_hat).cpu().numpy()

    generated_data = []
    for i in range(no):
        temp = generated_data_curr[i, :ori_time[i], :]
        generated_data.append(temp)

    # Renormalise back to original scale
    generated_data = np.array(generated_data) * max_val + min_val
    generated_data = [generated_data[i] for i in range(no)]

    return generated_data
