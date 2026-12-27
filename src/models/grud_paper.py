"""
GRU-D as published (Che et al., 2018), kept next to the project's own variant in grud.py.

Why a second one: grud.py feeds the input decay into the GRU gates but does not decay the hidden state, and it takes "never observed" as a
10,000-hour gap. The paper does both differently, and a baseline has to be the published method before "beats GRU-D" means anything:

  hidden decay   h_{t-1} <- gamma_h(delta_t) * h_{t-1}, gamma_h = exp(-max(0, W_h delta_t + b_h))   (full W_h)
  input decay    x_t     <- m*x + (1-m) * (gamma_x*x_last + (1-gamma_x)*mean)                       (diagonal W_x)
  delta_t        time since the last observation; for a feature never observed, time since the start

tests/test_grud_paper.py checks the recurrence against an independent implementation, PyPOTS (BSD-3-Clause). PyPOTS' own backbone is not
used directly: its per-step representation is taken BEFORE step t is read, so it is meant for whole-sequence classification, not for an
hourly prediction that may use the current hour.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.utils.challenge_utils import N_FEATURES


class TemporalDecay(nn.Module):
    """gamma = exp(-max(0, W delta + b)); ``diag`` keeps one decay per feature."""

    def __init__(self, input_size: int, output_size: int, diag: bool = False):
        super().__init__()
        bound = 1.0 / math.sqrt(output_size)
        shape = (output_size,) if diag else (output_size, input_size)
        self.diag = diag
        self.W = nn.Parameter(torch.empty(shape).uniform_(-bound, bound))
        self.b = nn.Parameter(torch.empty(output_size).uniform_(-bound, bound))

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        rate = delta * self.W + self.b if self.diag else nn.functional.linear(delta, self.W, self.b)
        return torch.exp(-torch.relu(rate))


def paper_deltas(m: torch.Tensor, delta_t: torch.Tensor) -> torch.Tensor:
    """(B, T, F) hours since the last observation strictly before each step (since the start if there was none)."""
    out = torch.zeros_like(m)
    for t in range(1, m.shape[1]):
        out[:, t] = delta_t[:, t, None] + (1 - m[:, t - 1]) * out[:, t - 1]
    return out


class GRUDPaper(nn.Module):
    def __init__(self, n_features: int = N_FEATURES, hidden_size: int = 256, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.register_buffer("x_mean", torch.zeros(n_features))  # filled from stats.json, as for grud.py
        self.decay_x = TemporalDecay(n_features, n_features, diag=True)
        self.decay_h = TemporalDecay(n_features, hidden_size)
        self.cell = nn.GRUCell(2 * n_features + hidden_size, hidden_size)
        self.head = nn.Sequential(  # same head as the other baselines
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def hidden_states(self, x: torch.Tensor, m: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
        """(B, T, hidden) state after reading each step; step t depends on steps <= t only."""
        h = x.new_zeros(x.shape[0], self.hidden_size)
        x_mean = self.x_mean.to(x.device)
        x_last = x_mean.expand_as(x[:, 0])
        states = []
        for t in range(x.shape[1]):
            observed, d = m[:, t], deltas[:, t]
            x_last = torch.where(observed > 0.5, x[:, t], x_last)
            gamma_x = self.decay_x(d)
            x_t = observed * x[:, t] + (1 - observed) * (gamma_x * x_last + (1 - gamma_x) * x_mean)
            h = h * self.decay_h(d)
            h = self.cell(torch.cat([x_t, h, observed], dim=1), h)
            states.append(h)
        return torch.stack(states, dim=1)

    def forward(
        self,
        x: torch.Tensor,           # (B, T, F)
        m: torch.Tensor,           # (B, T, F)
        delta_t: torch.Tensor,     # (B, T)    hours
        s: torch.Tensor,           # (B, T, F) unused: deltas follow the paper's definition instead
        attn_mask: torch.Tensor,   # (B, T)
    ) -> dict[str, torch.Tensor]:
        m = m.to(x.dtype)
        states = self.hidden_states(x, m, paper_deltas(m, delta_t.to(x.dtype)))
        return {"logit_sepsis": self.head(states) * attn_mask.unsqueeze(-1).to(x.dtype)}


def build_model(cfg: dict, **kwargs) -> GRUDPaper:
    m = cfg.get("model", {})
    return GRUDPaper(
        n_features=m.get("n_features", N_FEATURES),
        hidden_size=m.get("hidden_size", 256),
        dropout=m.get("dropout", 0.1),
    )
