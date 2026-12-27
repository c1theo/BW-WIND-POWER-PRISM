"""RTX 4060 PyTorch Multi-Scale Causal 1D-CNN + Physics-FiLM Architecture (`WindPhysicsFiLMNet`)
for BW-WIND-POWER-PRISM.

100% commercial-permissive PyTorch architecture.
Fuses multi-scale temporal convolution (k=3, 5, 7) over the strictly causal 24-hour aerodynamic,
baroclinic pressure, vertical shear, and circular wind-vector trajectory with Feature-wise Linear
Modulation (FiLM) conditioned on site terrain/elevation, diurnal harmonics, and turbine-curve slope.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn


class WindPhysicsFiLMNet(nn.Module):
    """Multi-Scale 1D-CNN over 24h causal atmospheric trajectory + Physics-FiLM conditioning."""

    def __init__(self, seq_channels: int = 12, cond_dim: int = 12, hidden: int = 64):
        super().__init__()
        c_branch = hidden // 2
        self.b3 = nn.Sequential(
            nn.Conv1d(seq_channels, c_branch, kernel_size=3, padding=1),
            nn.BatchNorm1d(c_branch),
            nn.GELU(),
        )
        self.b5 = nn.Sequential(
            nn.Conv1d(seq_channels, c_branch, kernel_size=5, padding=2),
            nn.BatchNorm1d(c_branch),
            nn.GELU(),
        )
        self.b7 = nn.Sequential(
            nn.Conv1d(seq_channels, c_branch, kernel_size=7, padding=3),
            nn.BatchNorm1d(c_branch),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Conv1d(c_branch * 3, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
        )
        self.act = nn.GELU()

        self.cond_enc = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.film_gamma = nn.Linear(hidden, hidden)
        self.film_beta = nn.Linear(hidden, hidden)

        self.head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, 1),
        )

    def forward(self, seq_x: torch.Tensor, cond_x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.b3(seq_x), self.b5(seq_x), self.b7(seq_x)], dim=1)
        h = self.proj(h)
        h = self.act(h + self.conv2(h))

        c_emb = self.cond_enc(cond_x)
        gamma = 1.0 + 0.25 * torch.tanh(self.film_gamma(c_emb)).unsqueeze(-1)
        beta = 0.25 * self.film_beta(c_emb).unsqueeze(-1)
        h_mod = h * gamma + beta

        h_last = h_mod[:, :, -1]
        h_mean = h_mod.mean(dim=-1)
        feat = torch.cat([h_last, h_mean, c_emb], dim=1)
        # Capacity factor bounded physically into [0, 100]%
        return 100.0 * torch.sigmoid(self.head(feat).squeeze(-1))


def fit_predict_wind_film_cnn(
    seq_tr: np.ndarray,
    cond_tr: np.ndarray,
    y_cf_tr: np.ndarray,
    seq_eval_list: list[np.ndarray],
    cond_eval_list: list[np.ndarray],
    epochs: int = 18,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> list[np.ndarray]:
    """Train WindPhysicsFiLMNet directly in RTX 4060 VRAM to eliminate Windows DataLoader overhead."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    s_mu = seq_tr.mean(axis=(0, 2), keepdims=True)
    s_sd = np.where(seq_tr.std(axis=(0, 2), keepdims=True) > 1e-6, seq_tr.std(axis=(0, 2), keepdims=True), 1.0)
    c_mu = cond_tr.mean(axis=0, keepdims=True)
    c_sd = np.where(cond_tr.std(axis=0, keepdims=True) > 1e-6, cond_tr.std(axis=0, keepdims=True), 1.0)

    def _norm_s(x: np.ndarray) -> np.ndarray:
        return np.clip((x - s_mu) / s_sd, -6.0, 6.0).astype(np.float32)

    def _norm_c(x: np.ndarray) -> np.ndarray:
        return np.clip((x - c_mu) / c_sd, -6.0, 6.0).astype(np.float32)

    x_seq_gpu = torch.from_numpy(_norm_s(seq_tr)).to(device)
    x_cond_gpu = torch.from_numpy(_norm_c(cond_tr)).to(device)
    y_gpu = torch.from_numpy(y_cf_tr.astype(np.float32)).to(device)
    n_samples = len(seq_tr)

    model = WindPhysicsFiLMNet(
        seq_channels=seq_tr.shape[1],
        cond_dim=cond_tr.shape[1],
        hidden=64,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_samples, generator=gen, device=device)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = model(x_seq_gpu[idx], x_cond_gpu[idx])
            loss = torch.mean((pred - y_gpu[idx]) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for sx, cx in zip(seq_eval_list, cond_eval_list):
            sx_t = torch.from_numpy(_norm_s(sx))
            cx_t = torch.from_numpy(_norm_c(cx))
            chunks = []
            for start in range(0, len(sx), 2048):
                b_s = sx_t[start : start + 2048].to(device, non_blocking=True)
                b_c = cx_t[start : start + 2048].to(device, non_blocking=True)
                chunks.append(model(b_s, b_c).cpu().numpy())
            preds.append(np.clip(np.concatenate(chunks).astype(np.float64), 0.0, 100.0))
    return preds
