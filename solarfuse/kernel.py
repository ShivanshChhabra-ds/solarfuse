"""One Triton kernel for the whole v3_trf_tcn forward pass (inference).

One program handles one sample. The sample's (L, H) activation tile never leaves registers / shared
memory between layers; weights are read from global memory (they total < 0.5 MB at H = 96 and stay
in L2, shared by every program). PyTorch eager runs the same forward as ~60 separate kernels, each
writing its (B, L, H) output to HBM and reading it back.

Tricks used:
  * causal dilated conv: a time shift by s steps is a (L_P x L_P) 0/1 matrix S_s, so
    conv(u) = sum_k S_{(2-k)d} @ u @ W_k^T  -- three small tensor-core matmuls, no register shuffles.
    Shift matmuls always run in exact fp32 ("ieee") so they move values without rounding them.
  * attention per head with pre-split weights (pack.py), softmax over the L real keys only.
  * FFN in 32-wide chunks of the 2H hidden layer, so the (L, 2H) intermediate is never materialised.
  * the per-sample tail (pooling, FiLM, MLP head, monotone quantiles) as vector code on the last row.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from .pack import (Packed, N_HEADS, N_LAYERS, CTX_DIM, CTX_P, FILM_HID, OUT_HID, BLOCK_FF, DILATIONS)
from .reference import ATTN_DIM, N_OUT

CTX_OFF = 5   # x[:, 0, 5:10]


@triton.jit
def _wt(ptr, N: tl.constexpr, K: tl.constexpr, stride: tl.constexpr, col0: tl.constexpr = 0):
    """Load W^T as a (K, N) tile from a row-major (N, stride) weight, columns col0..col0+K."""
    n = tl.arange(0, N)
    k = tl.arange(0, K)
    return tl.load(ptr + n[None, :] * stride + (col0 + k)[:, None])


@triton.jit
def _layernorm(x, g_ptr, b_ptr, H: tl.constexpr, H_P: tl.constexpr, eps: tl.constexpr):
    """Row LayerNorm over the first H of H_P columns (padded columns are zero in and out)."""
    cols = tl.arange(0, H_P)
    cmask = (cols < H)[None, :]
    mean = tl.sum(x, axis=1) / H
    d = tl.where(cmask, x - mean[:, None], 0.0)
    var = tl.sum(d * d, axis=1) / H
    rstd = 1.0 / tl.sqrt(var + eps)
    g = tl.load(g_ptr + cols)
    b = tl.load(b_ptr + cols)
    return d * rstd[:, None] * g[None, :] + b[None, :]


@triton.jit
def _mm(a, b, PREC: tl.constexpr):
    """Tile matmul with fp32 accumulation. PREC: "ieee" (exact fp32 FMA), "tf32" or "bf16" (tensor cores)."""
    if PREC == "bf16":
        return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), out_dtype=tl.float32)
    elif PREC == "bf16_emulated":
        # Triton's CPU interpreter returns garbage for bf16 tl.dot (3.9); this is the same arithmetic:
        # operands rounded to bf16, exact products, fp32 accumulation. Used only under TRITON_INTERPRET.
        return tl.dot(a.to(tl.bfloat16).to(tl.float32), b.to(tl.bfloat16).to(tl.float32), input_precision="ieee")
    else:
        return tl.dot(a, b, input_precision=PREC)


@triton.jit
def _shift(u, s: tl.constexpr, L_P: tl.constexpr, PREC: tl.constexpr):
    """Rows moved down by s (row t gets row t - s; zeros for t < s): causal left padding.

    S is 0/1 with one 1 per row, so S @ u only rounds u to the matmul's input format. The shifted rows
    feed straight into another matmul of the same precision, which rounds them to that format anyway,
    so running the shift at PREC is exactly as accurate as an fp32 shift, and much cheaper than the
    fp32 FMA path (which also costs registers)."""
    r = tl.arange(0, L_P)
    S = tl.where(r[:, None] - s == r[None, :], 1.0, 0.0)
    return _mm(S, u, PREC)


@triton.jit
def _softplus(x):
    # torch.nn.functional.softplus (beta=1, threshold=20)
    return tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))


@triton.jit
def _tanh(x):
    x = tl.minimum(tl.maximum(x, -15.0), 15.0)      # tanh saturates in fp32 well before 15
    return 1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))


@triton.jit
def fused_v3_kernel(
    x_ptr, img_ptr, out_ptr,
    w_in, b_in, w_conv, b_conv, g_conv, beta_conv, pos,
    wq, bq, wk, bk, wv, bv, wo, bo, g1, beta1, w1, b1, w2, b2, g2, beta2,
    ak, aq_h, aq_c, aq_b, av, ao, ao_b,
    f1, f1_b, fg, fg_b, fb, fb_b, o1, o1_b, o2, o2_b,
    stride_xb, stride_xt, stride_ib, stride_ob,
    L: tl.constexpr, F: tl.constexpr, H: tl.constexpr,
    L_P: tl.constexpr, F_P: tl.constexpr, H_P: tl.constexpr,
    DH_P: tl.constexpr, FF_P: tl.constexpr, NOUT: tl.constexpr, NOUT_P: tl.constexpr,
    NH: tl.constexpr, NL: tl.constexpr, A: tl.constexpr, BF: tl.constexpr,
    CTX_OFF: tl.constexpr, CTX_DIM: tl.constexpr, CTX_P: tl.constexpr,
    FILM_HID: tl.constexpr, OUT_HID: tl.constexpr,
    D0: tl.constexpr, D1: tl.constexpr,
    SCALE: tl.constexpr, EPS_C: tl.constexpr, EPS_E: tl.constexpr,
    HAS_IMG: tl.constexpr, PREC: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, L_P)
    cols_f = tl.arange(0, F_P)
    cols_h = tl.arange(0, H_P)
    row_ok = rows < L
    xb = x_ptr + pid * stride_xb

    # ---- input 1x1 conv: (L, F) @ (F, H)
    x = tl.load(xb + rows[:, None] * stride_xt + cols_f[None, :],
                mask=row_ok[:, None] & (cols_f < F)[None, :], other=0.0)
    u = _mm(x, _wt(w_in, H_P, F_P, F_P), PREC) + tl.load(b_in + cols_h)[None, :]
    u = tl.where(row_ok[:, None], u, 0.0)

    # ---- two causal dilated residual blocks: u += GELU(LN(conv_k3_d(u)))
    for blk in tl.static_range(2):
        d = D0 if blk == 0 else D1
        wc = w_conv + blk * 3 * H_P * H_P
        z = _mm(u, _wt(wc + 2 * H_P * H_P, H_P, H_P, H_P), PREC)          # tap k=2: shift 0
        z += _mm(_shift(u, d, L_P, PREC), _wt(wc + H_P * H_P, H_P, H_P, H_P), PREC)  # k=1: shift d
        z += _mm(_shift(u, 2 * d, L_P, PREC), _wt(wc, H_P, H_P, H_P), PREC)      # k=0: shift 2d
        z += tl.load(b_conv + blk * H_P + cols_h)[None, :]
        z = _layernorm(z, g_conv + blk * H_P, beta_conv + blk * H_P, H, H_P, EPS_C)
        u = u + _gelu(z)
    e = u + tl.load(pos + rows[:, None] * H_P + cols_h[None, :])

    # ---- Transformer encoder layers (post-norm, ReLU FFN)
    key_ok = row_ok[None, :]
    cols_dh = tl.arange(0, DH_P)
    for l in tl.static_range(NL):
        att = tl.zeros((L_P, H_P), dtype=tl.float32)
        for hd in tl.static_range(NH):
            base = (l * NH + hd) * DH_P * H_P
            bb = (l * NH + hd) * DH_P
            q = _mm(e, _wt(wq + base, DH_P, H_P, H_P), PREC) + tl.load(bq + bb + cols_dh)[None, :]
            k = _mm(e, _wt(wk + base, DH_P, H_P, H_P), PREC) + tl.load(bk + bb + cols_dh)[None, :]
            v = _mm(e, _wt(wv + base, DH_P, H_P, H_P), PREC) + tl.load(bv + bb + cols_dh)[None, :]
            s = _mm(q, tl.trans(k), PREC) * SCALE
            s = tl.where(key_ok, s, float("-inf"))
            p = tl.exp(s - tl.max(s, axis=1)[:, None])
            p = p / tl.sum(p, axis=1)[:, None]
            o = _mm(p, v, PREC)
            att += _mm(o, _wt(wo + (l * NH + hd) * H_P * DH_P, H_P, DH_P, DH_P), PREC)
        e = e + att + tl.load(bo + l * H_P + cols_h)[None, :]
        e = _layernorm(e, g1 + l * H_P, beta1 + l * H_P, H, H_P, EPS_E)
        ff = tl.zeros((L_P, H_P), dtype=tl.float32)
        for c in tl.static_range(FF_P // BF):
            cf = tl.arange(0, BF)
            a1 = _mm(e, _wt(w1 + l * FF_P * H_P + c * BF * H_P, BF, H_P, H_P), PREC)
            a1 = tl.maximum(a1 + tl.load(b1 + l * FF_P + c * BF + cf)[None, :], 0.0)
            ff += _mm(a1, _wt(w2 + l * H_P * FF_P, H_P, BF, FF_P, c * BF), PREC)
        e = e + ff + tl.load(b2 + l * H_P + cols_h)[None, :]
        e = _layernorm(e, g2 + l * H_P, beta2 + l * H_P, H, H_P, EPS_E)

    # ---- per-sample tail on the last time step
    h = tl.sum(tl.where((rows == L - 1)[:, None], e, 0.0), axis=0)                     # (H_P,)
    cc = tl.arange(0, CTX_P)
    ctx = tl.load(xb + CTX_OFF + cc, mask=cc < CTX_DIM, other=0.0)                       # x[b, 0, 5:10]
    ca = tl.arange(0, A)
    # additive attention pooling
    kk = _mm(e, _wt(ak, A, H_P, H_P), PREC)                           # (L_P, A)
    qa = tl.sum(tl.load(aq_h + ca[:, None] * H_P + cols_h[None, :]) * h[None, :], axis=1)
    qa += tl.sum(tl.load(aq_c + ca[:, None] * CTX_P + cc[None, :]) * ctx[None, :], axis=1)
    qa += tl.load(aq_b + ca)
    sc = tl.sum(_tanh(kk + qa[None, :]) * tl.load(av + ca)[None, :], axis=1)             # (L_P,)
    sc = tl.where(row_ok, sc, float("-inf"))
    al = tl.exp(sc - tl.max(sc, axis=0))
    al = al / tl.sum(al, axis=0)
    # h += a_o(sum_t al_t e_t) = sum_t al_t (e_t @ a_o^T): one tensor-core matmul on the tile instead of
    # an (H_P x H_P) elementwise matvec, which would hold the whole weight in registers
    eo = _mm(e, _wt(ao, H_P, H_P, H_P), PREC)                         # (L_P, H_P)
    h += tl.sum(al[:, None] * eo, axis=0) + tl.load(ao_b + cols_h)
    if HAS_IMG:
        h += tl.load(img_ptr + pid * stride_ib + cols_h, mask=cols_h < H, other=0.0)
    # FiLM on the target-time facts
    cfh = tl.arange(0, FILM_HID)
    fh = tl.sum(tl.load(f1 + cfh[:, None] * CTX_P + cc[None, :]) * ctx[None, :], axis=1) + tl.load(f1_b + cfh)
    fh = tl.maximum(fh, 0.0)
    gamma = tl.sum(_wt(fg, H_P, FILM_HID, FILM_HID) * fh[:, None], axis=0) + tl.load(fg_b + cols_h)
    beta = tl.sum(_wt(fb, H_P, FILM_HID, FILM_HID) * fh[:, None], axis=0) + tl.load(fb_b + cols_h)
    h = h * (1.0 + gamma) + beta
    # output MLP H -> 32 -> 21
    co = tl.arange(0, OUT_HID)
    y1 = tl.sum(tl.load(o1 + co[:, None] * H_P + cols_h[None, :]) * h[None, :], axis=1) + tl.load(o1_b + co)
    y1 = tl.maximum(y1, 0.0)
    cn = tl.arange(0, NOUT_P)
    y = tl.sum(_wt(o2, NOUT_P, OUT_HID, OUT_HID) * y1[:, None], axis=0) + tl.load(o2_b + cn)
    # mean, softplus scale, monotone quantiles (cumsum of first quantile + positive increments)
    sp = _softplus(y)
    inc = tl.where(cn == 2, y, sp * 0.1 + 1e-4)
    inc = tl.where((cn >= 2) & (cn < NOUT), inc, 0.0)
    qs = tl.cumsum(inc, axis=0)
    res = tl.where(cn == 0, y, tl.where(cn == 1, sp + 1e-3, qs))
    tl.store(out_ptr + pid * stride_ob + cn, res, mask=cn < NOUT)


ARG_ORDER = ["w_in", "b_in", "w_conv", "b_conv", "g_conv", "beta_conv", "pos",
             "wq", "bq", "wk", "bk", "wv", "bv", "wo", "bo", "g1", "beta1", "w1", "b1", "w2", "b2", "g2", "beta2",
             "ak", "aq_h", "aq_c", "aq_b", "av", "ao", "ao_b",
             "f1", "f1_b", "fg", "fg_b", "fb", "fb_b", "o1", "o1_b", "o2", "o2_b"]


def fused_forward(pk: Packed, x: torch.Tensor, img_emb: torch.Tensor | None = None,
                  precision: str = "ieee", num_warps: int = 4, num_stages: int = 1) -> torch.Tensor:
    """x (B, L, F) float32 -> (B, 21). img_emb (B, H) = model.cnn(im) or None.

    precision: "ieee" (exact fp32 matmuls), "tf32" (tensor-core TF32, ~1e-3 abs error) or "bf16"
    (tensor-core BF16 inputs, fp32 accumulation and fp32 elementwise math).
    """
    if x.dim() != 3 or x.shape[1] != pk.L or x.shape[2] != pk.F:
        raise ValueError(f"x must be (B, {pk.L}, {pk.F}), got {tuple(x.shape)}")
    if x.dtype != torch.float32:
        raise TypeError(f"x must be float32, got {x.dtype}")
    if precision not in ("ieee", "tf32", "bf16"):
        raise ValueError("precision must be 'ieee', 'tf32' or 'bf16'")
    dev = pk.t["w_in"].device
    if x.device != dev:
        raise ValueError(f"x is on {x.device}, packed weights on {dev}")
    x = x if x.stride(2) == 1 else x.contiguous()
    B = x.shape[0]
    out = torch.empty((B, N_OUT), device=x.device, dtype=torch.float32)
    has_img = img_emb is not None
    if has_img:
        if img_emb.shape != (B, pk.H) or img_emb.dtype != torch.float32:
            raise ValueError(f"img_emb must be float32 (B, {pk.H}), got {tuple(img_emb.shape)} {img_emb.dtype}")
        img_emb = img_emb if img_emb.stride(1) == 1 else img_emb.contiguous()
    if B == 0:
        return out
    img = img_emb if has_img else out          # dummy pointer when unused
    kprec = "bf16_emulated" if (precision == "bf16" and os.environ.get("TRITON_INTERPRET") == "1") else precision
    fused_v3_kernel[(B,)](
        x, img, out, *[pk.t[n] for n in ARG_ORDER],
        x.stride(0), x.stride(1), img.stride(0), out.stride(0),
        L=pk.L, F=pk.F, H=pk.H, L_P=pk.L_P, F_P=pk.F_P, H_P=pk.H_P,
        DH_P=pk.DH_P, FF_P=pk.FF_P, NOUT=N_OUT, NOUT_P=pk.NOUT_P,
        NH=N_HEADS, NL=N_LAYERS, A=ATTN_DIM, BF=BLOCK_FF,
        CTX_OFF=CTX_OFF, CTX_DIM=CTX_DIM, CTX_P=CTX_P, FILM_HID=FILM_HID, OUT_HID=OUT_HID,
        D0=DILATIONS[0], D1=DILATIONS[1],
        SCALE=float(pk.DH) ** -0.5, EPS_C=pk.eps_conv, EPS_E=pk.eps_enc,
        HAS_IMG=has_img, PREC=kprec,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out
