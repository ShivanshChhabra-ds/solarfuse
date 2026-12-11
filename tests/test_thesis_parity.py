"""The reference must be the thesis network, not a look-alike.

Builds v3_trf_tcn with build_model() from the real thesis file (set SOLAR_THESIS_SRC to the path of
solar_v41_thesis.py), loads its state_dict into V3TcnTrf (strict) and into the fused kernel, and
compares all three outputs. Skipped when the thesis file is not available.
"""
import importlib.util
import os

import pytest
import torch

import solarfuse as sf

SRC = os.environ.get("SOLAR_THESIS_SRC", "")


@pytest.mark.skipif(not os.path.isfile(SRC), reason="set SOLAR_THESIS_SRC=/path/to/solar_v41_thesis.py")
@pytest.mark.parametrize("H,use_img", [(32, False), (96, False), (48, True)])
def test_matches_thesis_build_model(H, use_img):
    spec = importlib.util.spec_from_file_location("solar_thesis", SRC)
    th = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(th)
    arch, opt = th.VARIANTS["v3_trf_tcn" if use_img else "v3_trf_tcn_noimg"]
    F, L, img_ch = 26, 24, 8
    torch.manual_seed(0)
    tm = th.build_model(arch, F, L, dict(hidden=H, drop=0.1, lr=1e-3, wd=0.0), opt, None, img_ch if use_img else 0)
    sf.randomize_(tm, seed=H)
    tm.eval()
    mine = sf.model_from_state_dict(tm.state_dict())
    assert (mine.cnn is not None) == use_img
    x = torch.randn(4, L, F)
    im = torch.randn(4, img_ch, 16, 16) if use_img else None
    with torch.no_grad():
        a, b = tm(x, im), mine(x, im)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(sf.FusedV3(mine)(x, im), a, rtol=1e-4, atol=1e-4)
