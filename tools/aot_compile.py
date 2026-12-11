"""Compile the fused kernel for a GPU architecture WITHOUT a GPU, and report registers / spills / shared
memory per configuration. Catches compile errors and register spills before you spend queue time.

    python tools/aot_compile.py --arch 90            # H100
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from solarfuse.kernel import fused_v3_kernel, ARG_ORDER, CTX_OFF
from solarfuse.pack import p2, N_HEADS, N_LAYERS, CTX_DIM, CTX_P, FILM_HID, OUT_HID, BLOCK_FF
from solarfuse.reference import ATTN_DIM, N_OUT


def compile_one(H, F=26, L=24, prec="ieee", num_warps=4, arch=90, has_img=False):
    DH = H // N_HEADS
    const = dict(L=L, F=F, H=H, L_P=p2(L), F_P=p2(F), H_P=p2(H, 32), DH_P=p2(DH), FF_P=p2(2 * H, BLOCK_FF),
                 NOUT=N_OUT, NOUT_P=p2(N_OUT, 32), NH=N_HEADS, NL=N_LAYERS, A=ATTN_DIM, BF=BLOCK_FF,
                 CTX_OFF=CTX_OFF, CTX_DIM=CTX_DIM, CTX_P=CTX_P, FILM_HID=FILM_HID, OUT_HID=OUT_HID,
                 D0=1, D1=2, SCALE=float(DH) ** -0.5, EPS_C=1e-5, EPS_E=1e-5, HAS_IMG=has_img, PREC=prec)
    ptrs = ["x_ptr", "img_ptr", "out_ptr"] + ARG_ORDER
    sig = {n: "*fp32" for n in ptrs}
    sig.update({n: "i32" for n in ("stride_xb", "stride_xt", "stride_ib", "stride_ob")})
    sig.update({k: "constexpr" for k in const})
    src = ASTSource(fn=fused_v3_kernel, signature=sig, constexprs=const)
    k = triton.compile(src, target=GPUTarget("cuda", arch, 32), options=dict(num_warps=num_warps, num_stages=1))
    return k


def _ptxas(arch):
    """The exact ptxas Triton itself uses for this architecture."""
    from triton.backends.nvidia.compiler import get_ptxas
    return get_ptxas(arch).path


def ptxas_stats(ptx, arch):
    """Registers per thread and spill bytes, from ptxas -v (the same assembler Triton uses)."""
    import re
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
        f.write(ptx)
    sm = f"sm_{arch}a" if arch >= 90 else f"sm_{arch}"
    r = subprocess.run([_ptxas(arch), "-v", f"-arch={sm}", f.name, "-o", os.devnull], capture_output=True, text=True)
    os.unlink(f.name)
    log = r.stdout + r.stderr
    regs = re.search(r"Used (\d+) registers", log)
    sp = re.search(r"(\d+) bytes spill stores", log)
    return (int(regs.group(1)) if regs else "?"), (int(sp.group(1)) if sp else "?")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=int, default=90)
    ap.add_argument("--hidden", type=int, nargs="+", default=[32, 48, 64, 96])
    ap.add_argument("--warps", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--prec", nargs="+", default=["ieee", "tf32"])
    a = ap.parse_args()
    print(f"{'H':>4} {'prec':>5} {'warps':>5} {'regs':>5} {'spills':>6} {'smem_B':>7}")
    for H in a.hidden:
        for prec in a.prec:
            for w in a.warps:
                k = compile_one(H, prec=prec, num_warps=w, arch=a.arch)
                regs, spills = ptxas_stats(k.asm["ptx"], a.arch)
                print(f"{H:>4} {prec:>5} {w:>5} {str(regs):>5} {str(spills):>6} {k.metadata.shared:>7}", flush=True)
