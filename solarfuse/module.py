"""Drop-in inference wrapper: FusedV3(model)(x, im) == model(x, im) for an eval-mode V3TcnTrf."""
from __future__ import annotations

import torch
from torch import nn

from .pack import pack
from .kernel import fused_forward


class FusedV3(nn.Module):
    def __init__(self, model: nn.Module, precision: str = "ieee", num_warps: int | None = None):
        super().__init__()
        self.packed = pack(model.eval())
        self.cnn = model.cnn            # the satellite CNN stays in PyTorch / cuDNN
        # 4 warps keep H <= 64 spill-free on sm_90; H = 96 (padded to 128) needs 8 (tools/aot_compile.py)
        self.precision = precision
        self.num_warps = num_warps or (4 if self.packed.H_P <= 64 else 8)
        if precision == "bf16":
            self.packed = self.packed.with_dot_dtype(torch.bfloat16)
        dev = next(model.parameters()).device
        self.packed.to(dev)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, im: torch.Tensor | None = None) -> torch.Tensor:
        emb = self.cnn(im).float() if (self.cnn is not None and im is not None) else None
        return fused_forward(self.packed, x, emb, self.precision, self.num_warps)
