"""Fused kernel vs the PyTorch reference.

Every case uses randomize_(): the thesis zero-initialises FiLM, a_o and the positional embedding, which
would hide bugs in those paths. Reference = float64 PyTorch, so the tolerance measures the kernel's
own error, not the reference's.
"""
import pytest
import torch

import solarfuse as sf
from solarfuse.pack import p2

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def _case(F, L, H, B, seed, use_img=False):
    m = sf.randomize_(sf.V3TcnTrf(F, L, H, use_img=use_img, img_ch=8), seed=seed).eval().to(DEV)
    g = torch.Generator().manual_seed(seed + 100)
    x = torch.randn(B, L, F, generator=g).to(DEV)
    im = torch.randn(B, 8, 16, 16, generator=g).to(DEV) if use_img else None
    with torch.no_grad():
        ref = m.double()(x.double(), None if im is None else im.double()).float()
    m.float()
    return m, x, im, ref


@pytest.mark.parametrize("H", [32, 48, 64, 96])          # the thesis tuning grid (GRID_WIDE["hidden"])
def test_hidden_sizes(H):
    m, x, im, ref = _case(26, 24, H, 5, seed=H)
    out = sf.FusedV3(m)(x)
    assert out.shape == (5, 21)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("F,L", [(26, 24), (10, 24), (26, 12), (17, 32), (26, 48)])
def test_feature_and_lookback(F, L):
    m, x, im, ref = _case(F, L, 64, 3, seed=F * 100 + L)
    torch.testing.assert_close(sf.FusedV3(m)(x), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("H", [32, 96])
def test_bf16(H):
    """BF16 tensor-core inputs, fp32 accumulation: error ~1e-3 to 5e-3 CSI on these random weights."""
    m, x, im, ref = _case(26, 24, H, 5, seed=H + 1)
    out = sf.FusedV3(m, precision="bf16")(x)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    assert sf.FusedV3(m, precision="bf16").packed.t["wq"].dtype == torch.bfloat16
    assert sf.FusedV3(m, precision="bf16").packed.t["bq"].dtype == torch.float32


def test_satellite_embedding():
    m, x, im, ref = _case(26, 24, 48, 4, seed=7, use_img=True)
    torch.testing.assert_close(sf.FusedV3(m)(x, im), ref, rtol=1e-4, atol=1e-4)


def test_batch_rows_independent():
    """Each output row depends only on its own input row (no cross-sample leakage through padding)."""
    m, x, _, _ = _case(26, 24, 64, 6, seed=3)
    f = sf.FusedV3(m)
    full = f(x)
    for i in (0, 5):
        torch.testing.assert_close(f(x[i:i + 1]), full[i:i + 1], rtol=0, atol=1e-6)


def test_non_contiguous_input():
    m, x, _, ref = _case(26, 24, 32, 4, seed=11)
    xs = torch.cat([x, torch.zeros_like(x)], 2)[:, :, :26]      # stride(1) = 52
    assert not xs.is_contiguous()
    torch.testing.assert_close(sf.FusedV3(m)(xs), ref, rtol=1e-4, atol=1e-4)


def test_quantiles_monotone_and_scale_positive():
    m, x, _, _ = _case(26, 24, 64, 8, seed=5)
    out = sf.FusedV3(m)(x * 5)
    assert torch.all(out[:, 1] > 1e-3 - 1e-7)
    assert torch.all(out[:, 3:] - out[:, 2:-1] >= 1e-4 - 1e-6)


def test_extreme_inputs_finite():
    m, x, _, ref = _case(26, 24, 64, 3, seed=9)
    big = x * 1e3
    with torch.no_grad():
        r = m.double()(big.double()).float(); m.float()
    out = sf.FusedV3(m)(big)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, r, rtol=1e-3, atol=1e-3)


def test_empty_batch():
    m, x, _, _ = _case(26, 24, 32, 1, seed=1)
    assert sf.FusedV3(m)(x[:0]).shape == (0, 21)


def test_input_validation():
    m, x, _, _ = _case(26, 24, 32, 2, seed=1)
    f = sf.FusedV3(m)
    with pytest.raises(ValueError):
        f(x[:, :, :20])
    with pytest.raises(TypeError):
        f(x.double())
    with pytest.raises(ValueError):
        sf.pack(m.train())
    with pytest.raises(ValueError):
        sf.fused_forward(sf.pack(m.eval()), x, precision="fp16")


def test_padding_helper():
    assert [p2(n) for n in (1, 16, 17, 24, 26, 48, 96)] == [16, 16, 32, 32, 32, 64, 128]


@pytest.mark.skipif(DEV != "cuda", reason="TF32 tensor cores need a GPU")
def test_tf32_large_batch():
    m, x, _, ref = _case(26, 24, 96, 4096, seed=2)
    out = sf.FusedV3(m, precision="tf32")(x)
    err = (out - ref).abs().max().item()
    assert err < 2e-2, err


@pytest.mark.skipif(DEV != "cuda", reason="BF16 tensor cores need a GPU")
def test_bf16_large_batch():
    m, x, _, ref = _case(26, 24, 64, 4096, seed=4)
    out = sf.FusedV3(m, precision="bf16")(x)
    err = (out - ref).abs().max().item()
    assert err < 5e-2, err
