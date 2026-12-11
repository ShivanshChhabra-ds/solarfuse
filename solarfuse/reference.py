"""PyTorch reference for the thesis backbone ``v3_trf_tcn`` (solar_v41_thesis.py, build_model, class V3).

This is the same network as V3(bb="tcntrf", attn=True, skip=False) in the thesis code, with the same
attribute names, so a state_dict saved from the thesis pipeline loads into it unchanged
(``tests/test_thesis_parity.py`` checks this against the real thesis file when it is available).

Forward path (B = batch, L = lookback hours, F = input channels, H = hidden):
    x (B, L, F)
    -> 1x1 conv F->H
    -> 2 causal dilated residual blocks (k=3, dilation 1 and 2; LayerNorm over channels; exact GELU)
    -> + learned positional embedding
    -> 2-layer Transformer encoder (4 heads, FFN 2H, ReLU, post-norm)
    -> h = last time step; additive attention pooling with a target-time query (H+5 -> 16)
    -> + satellite embedding (optional, from the small CNN)
    -> FiLM on the 5 target-time facts x[:, 0, 5:10]
    -> MLP head H->32->21: mean, Cauchy scale, 19 monotone quantiles
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F_

NQ = 19          # quantile levels 0.05..0.95
N_OUT = 2 + NQ   # mean, scale, quantiles
CTX = slice(5, 10)  # target-time facts: clear-sky at target + 4 target-time sin/cos
ATTN_DIM = 16


class CausalDilatedResidual(nn.Module):
    """Causal temporal convolution with per-time-step channel normalisation (thesis code, unchanged)."""

    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.pad = nn.ConstantPad1d((2 * dilation, 0), 0.0)
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.norm = nn.LayerNorm(channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(self.pad(x))
        z = self.norm(z.transpose(1, 2)).transpose(1, 2)
        return self.act(z)


class V3TcnTrf(nn.Module):
    """The thesis model ``v3_trf_tcn`` (``use_img=True``) or ``v3_trf_tcn_noimg`` (``use_img=False``)."""

    def __init__(self, n_features: int, lookback: int = 24, hidden: int = 64, dropout: float = 0.0,
                 use_img: bool = False, img_ch: int = 8):
        super().__init__()
        F, L, H, p = n_features, lookback, hidden, dropout
        self.n_features, self.lookback, self.hidden = F, L, H
        self.bb, self.attn = "tcntrf", True
        self.inp = nn.Conv1d(F, H, 1)
        self.blocks = nn.ModuleList([CausalDilatedResidual(H, d) for d in (1, 2)])
        self.gru = None
        self.pos = nn.Parameter(torch.zeros(1, L, H))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(H, 4, 2 * H, p, batch_first=True), 2)
        self.film = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 2 * H))
        nn.init.zeros_(self.film[2].weight); nn.init.zeros_(self.film[2].bias)
        self.cnn = (nn.Sequential(nn.Conv2d(img_ch, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                                  nn.Flatten(), nn.Linear(32, H)) if use_img else None)
        self.out = nn.Sequential(nn.Dropout(p), nn.Linear(H, 32), nn.ReLU(), nn.Linear(32, N_OUT))
        A = ATTN_DIM
        self.a_k = nn.Linear(H, A, bias=False)
        self.a_q = nn.Linear(H + 5, A)
        self.a_v = nn.Linear(A, 1, bias=False)
        self.a_o = nn.Linear(H, H)
        nn.init.zeros_(self.a_o.weight); nn.init.zeros_(self.a_o.bias)
        self.skip = None

    def backbone(self, x: torch.Tensor) -> torch.Tensor:
        """Encoder output O (B, L, H)."""
        u = self.inp(x.transpose(1, 2))
        for block in self.blocks:
            u = u + block(u)
        return self.enc(u.transpose(1, 2) + self.pos)

    def forward(self, x: torch.Tensor, im: torch.Tensor | None = None) -> torch.Tensor:
        H = self.hidden
        O = self.backbone(x)
        h = O[:, -1]
        ctx = x[:, 0, CTX]
        q = self.a_q(torch.cat([h, ctx], 1))[:, None, :]
        al = torch.softmax(self.a_v(torch.tanh(self.a_k(O) + q)).squeeze(-1), 1)
        h = h + self.a_o((al[:, :, None] * O).sum(1))
        if self.cnn is not None and im is not None:
            h = h + self.cnn(im)
        gb = self.film(ctx)
        o = self.out(h * (1 + gb[:, :H]) + gb[:, H:])
        q = torch.cumsum(torch.cat([o[:, 2:3], F_.softplus(o[:, 3:]) * 0.1 + 1e-4], 1), 1)
        return torch.cat([o[:, 0:1], F_.softplus(o[:, 1:2]) + 1e-3, q], 1)


def randomize_(model: nn.Module, seed: int = 0, scale: float = 0.3) -> nn.Module:
    """Give every parameter (including the zero-initialised FiLM, a_o and positional embedding) random
    values. Tests and benchmarks use this: with the thesis' zero inits, a wrong FiLM or pooling path
    would still produce correct-looking outputs."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                prm.copy_(1.0 + 0.1 * torch.randn(prm.shape, generator=g))
            else:
                fan_in = prm.shape[-1] if prm.ndim > 1 else 1
                prm.copy_(torch.randn(prm.shape, generator=g) * scale / max(1.0, fan_in ** 0.5) * 2)
    return model


def model_from_state_dict(sd: dict, lookback: int | None = None) -> V3TcnTrf:
    """Build a V3TcnTrf whose sizes match a thesis state_dict, and load it (strict)."""
    H, F = sd["inp.weight"].shape[:2]
    L = sd["pos"].shape[1] if lookback is None else lookback
    use_img = any(k.startswith("cnn.") for k in sd)
    img_ch = sd["cnn.0.weight"].shape[1] if use_img else 8
    m = V3TcnTrf(F, L, H, use_img=use_img, img_ch=img_ch)
    m.load_state_dict(sd, strict=True)
    return m.eval()
