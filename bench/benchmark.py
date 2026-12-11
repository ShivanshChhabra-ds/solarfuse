"""Benchmark the fused kernel against PyTorch on a GPU (H100 target).

Methods (each: median latency of one forward pass over a batch, via triton.testing.do_bench):
  eager          PyTorch eval + inference_mode (uses the native TransformerEncoder fast path), fp32
  eager_tf32     same with TF32 matmuls/convs allowed
  cudagraph      eager forward captured once in a CUDA graph (removes launch overhead; strongest
                 cheap baseline, because at these sizes PyTorch is launch-bound)
  compile        torch.compile(mode="max-autotune-no-cudagraphs")        [--compile]
  compile_cg     torch.compile(mode="max-autotune"), includes CUDA graphs [--compile]
  fused_ieee_wN  this kernel, exact fp32 matmuls, N warps per program
  fused_tf32_wN  this kernel, TF32 tensor cores
  fused_bf16_wN  this kernel, BF16 tensor-core inputs, fp32 accumulation
  eager_bf16     PyTorch under torch.autocast(bfloat16): the fair comparison for fused_bf16
  fused_<p>_cg   best fused config of precision p inside a CUDA graph

For every (hidden, batch, method) it records latency quantiles, throughput, peak extra memory,
the number of GPU kernels one forward launches (torch.profiler), and the max abs error of the
output against a float64 PyTorch run of the same weights and inputs.

Data:
  default      random weights (randomize_: every path non-zero) and random N(0,1) inputs. Timing does
               not depend on values; this is fine for speed.
  --real F.pt  trained thesis weights + real input windows dumped by tools/patch_save_for_bench.py.
               Errors are then measured on real forecasts, and also reported in W/m^2 equivalent
               (CSI error x 1000 W/m^2 clear-sky, an upper bound for Indian sites).

    python bench/benchmark.py --out results/ --compile
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import triton
from triton.testing import do_bench

import solarfuse as sf

COLS = ["gpu", "data", "hidden", "batch", "method", "ms_p20", "ms_p50", "ms_p80", "samples_per_s",
        "speedup_vs_eager", "speedup_vs_best_pytorch", "peak_extra_mb", "kernels_per_forward", "max_abs_err", "max_abs_err_wm2"]


def kernels_per_forward(fn) -> int:
    from torch.profiler import profile, ProfilerActivity
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn(); torch.cuda.synchronize()
    return sum(1 for e in prof.events() if e.device_type.name == "CUDA" and "Memcpy" not in e.name
               and "Memset" not in e.name)


def peak_extra_mb(fn) -> float:
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn(); torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def graphed(fn, warm=3):
    """Capture fn() (static inputs) in a CUDA graph; returns replay callable and the static output."""
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warm):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    return (lambda: (g.replay(), out)[1]), out


def set_tf32(on: bool):
    torch.backends.cuda.matmul.allow_tf32 = on
    torch.backends.cudnn.allow_tf32 = on


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results")
    ap.add_argument("--hidden", type=int, nargs="+", default=[32, 48, 64, 96])
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 16, 256, 1024, 8192, 65536])
    ap.add_argument("--features", type=int, default=26)
    ap.add_argument("--lookback", type=int, default=24)
    ap.add_argument("--warps", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--precisions", nargs="+", default=["ieee", "tf32", "bf16"], choices=["ieee", "tf32", "bf16"],
                    help="fused-kernel precisions to run; drop ieee on slow machines (long compile, slow kernel)")
    ap.add_argument("--compile", action="store_true", help="also benchmark torch.compile (slow to build)")
    ap.add_argument("--real", default=None, help="file written by tools/patch_save_for_bench.py")
    ap.add_argument("--rep_ms", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("needs a CUDA GPU (use pytest for CPU correctness checks)")
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    gpu = torch.cuda.get_device_name()
    env = dict(gpu=gpu, capability=list(torch.cuda.get_device_capability()), torch=torch.__version__,
               triton=triton.__version__, cuda=torch.version.cuda, python=platform.python_version(),
               host=platform.node(), time=time.strftime("%Y-%m-%d %H:%M:%S"), args=vars(a))
    json.dump(env, open(os.path.join(a.out, "env.json"), "w"), indent=2)
    print(json.dumps(env, indent=2), flush=True)

    real = torch.load(a.real, map_location="cpu") if a.real else None
    configs = []
    if real is not None:
        m = sf.model_from_state_dict(real["state_dict"])
        configs.append((m.hidden, m, real["X"].float(), real.get("IM")))
        print(f"real data: hidden={m.hidden}, {len(real['X'])} windows, images={'IM' in real and real['IM'] is not None}")
    else:
        for H in a.hidden:
            m = sf.randomize_(sf.V3TcnTrf(a.features, a.lookback, H), seed=a.seed + H).eval()
            g = torch.Generator().manual_seed(a.seed)
            configs.append((H, m, torch.randn(max(a.batch), a.lookback, a.features, generator=g), None))

    path = os.path.join(a.out, "results.csv")
    new = not os.path.exists(path)
    fh = open(path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=COLS)
    if new:
        w.writeheader()

    for H, model, X_all, IM_all in configs:
        model = model.to(dev).eval()
        ref64 = sf.V3TcnTrf(model.n_features, model.lookback, H, use_img=model.cnn is not None,
                            img_ch=model.cnn[0].in_channels if model.cnn is not None else 8)
        ref64.load_state_dict(model.state_dict()); ref64 = ref64.double().to(dev).eval()
        fused = {(p, nw): sf.FusedV3(model, precision=p, num_warps=nw) for p in a.precisions for nw in a.warps}
        compiled = {}
        if a.compile:
            compiled["compile"] = torch.compile(model, mode="max-autotune-no-cudagraphs", dynamic=False)
            compiled["compile_cg"] = torch.compile(model, mode="max-autotune", dynamic=False)
        for B in a.batch:
            if B > len(X_all):
                reps = -(-B // len(X_all))
                X_all = X_all.repeat(reps, 1, 1)
                IM_all = IM_all.repeat(reps, 1, 1, 1) if IM_all is not None else None
            x = X_all[:B].to(dev).contiguous()
            im = IM_all[:B].to(dev) if IM_all is not None else None
            with torch.no_grad():
                ref = ref64(x.double(), None if im is None else im.double()).float()

            methods = {}
            def eager():
                with torch.inference_mode():
                    return model(x, im)
            methods["eager"] = (eager, False)
            methods["eager_tf32"] = (eager, True)
            def eager_bf16():
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    return model(x, im).float()
            methods["eager_bf16"] = (eager_bf16, False)
            set_tf32(False)
            try:
                methods["cudagraph"] = (graphed(eager)[0], False)
            except Exception as ex:
                print(f"  [fail] H={H} B={B} cudagraph capture: {type(ex).__name__}: {ex}", flush=True)
            for name, cm in compiled.items():
                def run_c(cm=cm):
                    with torch.inference_mode():
                        return cm(x, im)
                methods[name] = (run_c, False)
            for (p, nw), fm in fused.items():
                methods[f"fused_{p}_w{nw}"] = ((lambda fm=fm: fm(x, im)), False)

            rows = {}
            for name, (fn, tf32) in methods.items():
                set_tf32(tf32)
                try:
                    out = fn(); torch.cuda.synchronize()
                    q20, q50, q80 = do_bench(fn, warmup=25, rep=a.rep_ms, quantiles=[0.2, 0.5, 0.8])
                    err = (out.float() - ref).abs().max().item()
                    rows[name] = dict(ms_p20=q20, ms_p50=q50, ms_p80=q80, max_abs_err=err,
                                      kernels_per_forward=kernels_per_forward(fn), peak_extra_mb=peak_extra_mb(fn))
                except Exception as ex:          # keep going: one failing baseline must not lose the run
                    print(f"  [fail] H={H} B={B} {name}: {type(ex).__name__}: {ex}", flush=True)
            set_tf32(False)
            # best fused config of each tensor-core precision, also inside a CUDA graph (same footing as `cudagraph`)
            for prec in ("tf32", "bf16"):
                best = min((n for n in rows if n.startswith(f"fused_{prec}_w")), key=lambda n: rows[n]["ms_p50"], default=None)
                if not best:
                    continue
                fm = fused[(prec, int(best.rsplit("_w", 1)[1]))]
                try:
                    fn, out = graphed(lambda fm=fm: fm(x, im))
                    q20, q50, q80 = do_bench(fn, warmup=25, rep=a.rep_ms, quantiles=[0.2, 0.5, 0.8])
                    rows[f"fused_{prec}_cg"] = dict(ms_p20=q20, ms_p50=q50, ms_p80=q80, max_abs_err=(fn().float() - ref).abs().max().item(),
                                                    kernels_per_forward=kernels_per_forward(fn), peak_extra_mb=peak_extra_mb(fn))
                except Exception as ex:
                    print(f"  [fail] H={H} B={B} fused_{prec}_cg: {type(ex).__name__}: {ex}", flush=True)
            base = rows.get("eager", {}).get("ms_p50", float("nan"))
            best_pt = min((rows[n]["ms_p50"] for n in ("eager", "cudagraph") if n in rows), default=float("nan"))
            for name, r in rows.items():
                rec = dict(gpu=gpu, data="real" if real is not None else "synthetic", hidden=H, batch=B, method=name,
                           samples_per_s=B / (r["ms_p50"] / 1e3), speedup_vs_eager=base / r["ms_p50"],
                           speedup_vs_best_pytorch=best_pt / r["ms_p50"],
                           max_abs_err_wm2=r["max_abs_err"] * 1000.0, **r)
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in rec.items()})
                print(f"H={H:3d} B={B:6d} {name:16s} {r['ms_p50']*1e3:10.1f} us  x{rec['speedup_vs_eager']:5.2f}"
                      f"  err={r['max_abs_err']:.2e}  kernels={r['kernels_per_forward']}  mem={r['peak_extra_mb']:.1f}MB", flush=True)
            fh.flush()
    fh.close()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
