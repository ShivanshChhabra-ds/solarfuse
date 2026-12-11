"""Rearrange V3TcnTrf weights into zero-padded, kernel-friendly fp32 buffers.

Every dimension the kernel multiplies over is padded to a power of two (at least 16, the minimum
``tl.dot`` tile), with zeros. Zero padding is exact: padded channels stay zero through every
layer (LayerNorm statistics are taken over the real H only; GELU(0) = 0; padded LayerNorm gamma
and beta are 0), so the kernel needs no masks on weight loads.

Attention weights are split per head ahead of time, so the kernel loads one head's Q/K/V slice
as a plain (DH_P, H_P) tile instead of reshaping in registers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .reference import V3TcnTrf, ATTN_DIM, N_OUT

N_HEADS = 4
N_LAYERS = 2
DILATIONS = (1, 2)
CTX_DIM, CTX_P = 5, 8
FILM_HID, OUT_HID = 16, 32
BLOCK_FF = 32
DOT_WEIGHTS = ("w_in", "w_conv", "wq", "wk", "wv", "wo", "w1", "w2", "ak", "ao")   # used only as tl.dot operands


def p2(n: int, lo: int = 16) -> int:
    """Next power of two >= max(n, lo)."""
    v = lo
    while v < n:
        v *= 2
    return v


@dataclass
class Packed:
    L: int
    F: int
    H: int
    L_P: int
    F_P: int
    H_P: int
    DH: int
    DH_P: int
    FF_P: int
    NOUT_P: int
    has_cnn: bool
    eps_conv: float
    eps_enc: float
    t: dict = field(default_factory=dict)   # name -> tensor, in the kernel's argument order

    def with_dot_dtype(self, dtype) -> "Packed":
        """Copy whose matmul weights are stored in `dtype` (e.g. bf16: half the bytes and registers).
        Biases, LayerNorm and the per-sample tail stay fp32."""
        t = {k: (v.to(dtype) if k in DOT_WEIGHTS else v) for k, v in self.t.items()}
        return Packed(**{**self.__dict__, "t": t})

    def to(self, device) -> "Packed":
        self.t = {k: v.to(device) for k, v in self.t.items()}
        return self


def _pad(w: torch.Tensor, shape: tuple) -> torch.Tensor:
    out = torch.zeros(shape, dtype=torch.float32)
    out[tuple(slice(0, s) for s in w.shape)] = w.detach().float().cpu()
    return out


@torch.no_grad()
def pack(model: V3TcnTrf) -> Packed:
    if model.training:
        raise ValueError("pack() expects model.eval(): the fused kernel is inference-only (no dropout)")
    F, L, H = model.n_features, model.lookback, model.hidden
    if H % N_HEADS:
        raise ValueError(f"hidden={H} is not divisible by {N_HEADS} heads")
    DH = H // N_HEADS
    L_P, F_P, H_P, DH_P = p2(L), p2(F), p2(H, 32), p2(DH)
    FF = 2 * H
    FF_P = p2(FF, BLOCK_FF)
    NOUT_P = p2(N_OUT, 32)
    if L_P > 64:
        raise ValueError(f"lookback {L} > 64 is not supported by this kernel (one sample per program)")
    layers = list(model.enc.layers)
    assert len(layers) == N_LAYERS and len(model.blocks) == len(DILATIONS)
    for lay in layers:
        if getattr(lay, "norm_first", False):
            raise ValueError("kernel implements post-norm encoder layers (PyTorch default)")
        if lay.activation_relu_or_gelu != 1:
            raise ValueError("kernel implements the ReLU feed-forward (PyTorch default)")
    t = {}
    t["w_in"] = _pad(model.inp.weight[:, :, 0], (H_P, F_P))
    t["b_in"] = _pad(model.inp.bias, (H_P,))
    wc = torch.zeros(len(DILATIONS), 3, H_P, H_P)
    bc, gc, betac = (torch.zeros(len(DILATIONS), H_P) for _ in range(3))
    for i, blk in enumerate(model.blocks):
        for k in range(3):
            wc[i, k] = _pad(blk.conv.weight[:, :, k], (H_P, H_P))
        bc[i] = _pad(blk.conv.bias, (H_P,))
        gc[i] = _pad(blk.norm.weight, (H_P,))
        betac[i] = _pad(blk.norm.bias, (H_P,))
    t.update(w_conv=wc, b_conv=bc, g_conv=gc, beta_conv=betac)
    t["pos"] = _pad(model.pos[0], (L_P, H_P))

    def heads(w, b):          # w (H, H), b (H,) -> (NH, DH_P, H_P), (NH, DH_P)
        W = torch.zeros(N_HEADS, DH_P, H_P); B = torch.zeros(N_HEADS, DH_P)
        for hd in range(N_HEADS):
            W[hd] = _pad(w[hd * DH:(hd + 1) * DH], (DH_P, H_P))
            B[hd] = _pad(b[hd * DH:(hd + 1) * DH], (DH_P,))
        return W, B

    names = ["wq", "bq", "wk", "bk", "wv", "bv", "wo", "bo", "g1", "beta1", "w1", "b1", "w2", "b2", "g2", "beta2"]
    acc = {n: [] for n in names}
    for lay in layers:
        sa = lay.self_attn
        w_in, b_in = sa.in_proj_weight, sa.in_proj_bias
        for j, (wn, bn) in enumerate((("wq", "bq"), ("wk", "bk"), ("wv", "bv"))):
            W, B = heads(w_in[j * H:(j + 1) * H], b_in[j * H:(j + 1) * H])
            acc[wn].append(W); acc[bn].append(B)
        wo = sa.out_proj.weight            # (H_out, H_in); head hd uses input columns hd*DH:(hd+1)*DH
        Wo = torch.zeros(N_HEADS, H_P, DH_P)
        for hd in range(N_HEADS):
            Wo[hd] = _pad(wo[:, hd * DH:(hd + 1) * DH], (H_P, DH_P))
        acc["wo"].append(Wo); acc["bo"].append(_pad(sa.out_proj.bias, (H_P,)))
        acc["g1"].append(_pad(lay.norm1.weight, (H_P,))); acc["beta1"].append(_pad(lay.norm1.bias, (H_P,)))
        acc["w1"].append(_pad(lay.linear1.weight, (FF_P, H_P))); acc["b1"].append(_pad(lay.linear1.bias, (FF_P,)))
        acc["w2"].append(_pad(lay.linear2.weight, (H_P, FF_P))); acc["b2"].append(_pad(lay.linear2.bias, (H_P,)))
        acc["g2"].append(_pad(lay.norm2.weight, (H_P,))); acc["beta2"].append(_pad(lay.norm2.bias, (H_P,)))
    for n in names:
        t[n] = torch.stack(acc[n]).contiguous()

    A = ATTN_DIM
    t["ak"] = _pad(model.a_k.weight, (A, H_P))
    t["aq_h"] = _pad(model.a_q.weight[:, :H], (A, H_P))
    t["aq_c"] = _pad(model.a_q.weight[:, H:], (A, CTX_P))
    t["aq_b"] = _pad(model.a_q.bias, (A,))
    t["av"] = _pad(model.a_v.weight[0], (A,))
    t["ao"] = _pad(model.a_o.weight, (H_P, H_P))
    t["ao_b"] = _pad(model.a_o.bias, (H_P,))
    f1, f2 = model.film[0], model.film[2]
    t["f1"] = _pad(f1.weight, (FILM_HID, CTX_P)); t["f1_b"] = _pad(f1.bias, (FILM_HID,))
    t["fg"] = _pad(f2.weight[:H], (H_P, FILM_HID)); t["fg_b"] = _pad(f2.bias[:H], (H_P,))
    t["fb"] = _pad(f2.weight[H:], (H_P, FILM_HID)); t["fb_b"] = _pad(f2.bias[H:], (H_P,))
    o1, o2 = model.out[1], model.out[3]
    t["o1"] = _pad(o1.weight, (OUT_HID, H_P)); t["o1_b"] = _pad(o1.bias, (OUT_HID,))
    t["o2"] = _pad(o2.weight, (NOUT_P, OUT_HID)); t["o2_b"] = _pad(o2.bias, (NOUT_P,))
    t = {k: v.contiguous() for k, v in t.items()}
    eps_c = {b.norm.eps for b in model.blocks}; eps_e = {e for lay in layers for e in (lay.norm1.eps, lay.norm2.eps)}
    assert len(eps_c) == 1 and len(eps_e) == 1
    return Packed(L, F, H, L_P, F_P, H_P, DH, DH_P, FF_P, NOUT_P, model.cnn is not None,
                  eps_c.pop(), eps_e.pop(), t)
