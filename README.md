# solarfuse: a solar forecasting Transformer in one GPU kernel

**One Triton kernel runs the full forward pass of a probabilistic solar-irradiance forecaster**:
causal TCN, Transformer encoder, attention pooling, FiLM and a 21-output quantile head. PyTorch runs
the same computation as about 80 separate kernels.

* **Up to 16x faster than PyTorch** (RTX 4050 Laptop, BF16, batch 8192; 4x to 16x across model sizes)
* **More accurate than PyTorch's own BF16 mode**: max error 0.004 vs 0.013 in clear-sky index
* **No intermediate activations**: 2.6 MB extra memory at batch 32768, vs up to 2.3 GB for PyTorch
* **Proven to be the same model**: 22 tests, including bit-exact parity with the thesis code

<p align="center">
  <img src="results/rtx4050_v2/speedup.png" width="48%" alt="Speedup over the faster of PyTorch eager and CUDA-graphed PyTorch, by batch size">
  <img src="results/rtx4050_v2/latency_H64.png" width="48%" alt="Latency per forward pass vs batch size at hidden 64">
</p>

The model is the zero-shot forecaster from my M.Tech thesis (20 Indian sites, no irradiance history at
the target site). How it works, and the four problems that made it interesting:
**[WRITEUP.md](WRITEUP.md)**.

> Measured on an RTX 4050 Laptop GPU (sm_89) with synthetic weights and inputs, which is fine for
> timing. H100 numbers and a run on the trained thesis model with real data are next
> (`jobs/job_bench.pbs`, `tools/patch_save_for_bench.py`).

## Quick start

```python
import torch, solarfuse as sf

model = sf.V3TcnTrf(n_features=26, lookback=24, hidden=64).cuda().eval()   # or sf.model_from_state_dict(sd)
fused = sf.FusedV3(model, precision="bf16")                                # "ieee" | "tf32" | "bf16"
x = torch.randn(8192, 24, 26, device="cuda")
out = fused(x)            # (8192, 21): mean, Cauchy scale, 19 monotone quantiles
```

## What is fused

```
x (B, 24, 26) ──┬─► 1x1 conv ─► [causal conv k3 d1 ─► LN ─► GELU] + res ─► [… d2 …] + res ─► + pos
                │      ─► 2 x Transformer layer (4-head attention, post-LN, ReLU FFN 2H, post-LN)
                │      ─► h = last step;  additive attention pooling (query = h ‖ target facts)
   (satellite CNN in cuDNN, optional) ─► + image embedding
                └─ target facts x[:,0,5:10] ─► FiLM (γ, β) ─► MLP H→32→21
                                              ─► mean, softplus scale, 19 monotone quantiles
```

All of that is in `fused_v3_kernel` (`solarfuse/kernel.py`). One program handles one forecast
window, and the activation tile never goes to HBM. Only the satellite CNN is left to cuDNN, and its
32-to-H embedding is passed into the kernel.

### Design decisions

| Problem | What the kernel does |
|---|---|
| Causal dilated conv needs time shifts, and Triton has no cross-row register shuffle | Shift by s steps = multiply by a 0/1 matrix S_s (L×L). The conv becomes `Σ_k S_(2-k)d · u · W_kᵀ`: tensor-core matmuls, and the zero left-padding comes for free. Shift matmuls always run in exact fp32, so they move values without rounding them. |
| Odd sizes (H = 48 or 96, head dim 12 or 24, F = 26, L = 24) vs power-of-two tiles of at least 16 for `tl.dot` | `pack.py` zero-pads every weight once on the host. Padding is exact: LayerNorm statistics use the real H, and padded γ/β are 0, so padded channels stay 0 through every layer. Padded time steps are masked out of attention and pooling keys. |
| Multi-head attention without reshapes in registers | Q/K/V/O weights are pre-split per head in `pack.py`, so each head is plain `(L, DH)` matmuls. |
| The FFN's (L, 2H) intermediate | Computed in 32-wide chunks and accumulated straight into the output, never stored whole. |
| `a_o(Σ_t α_t e_t)` as a matvec would hold an H×H weight in registers | Rewritten as `Σ_t α_t (e_t · a_oᵀ)`: one tensor-core matmul on the tile. |
| Zero-initialised FiLM, `a_o` and positional embedding in the thesis code would hide bugs in tests | `randomize_()` makes every path non-zero in every test and benchmark. |

## Correctness evidence

`python -m pytest -q` (on CPU it runs the same kernel source through Triton's interpreter):

* all four hidden sizes of the tuning grid (32, 48, 64, 96), several F and L (12 to 48), with and
  without the satellite embedding; reference = float64 PyTorch, tolerance 1e-4, observed about 4e-7
* rows are independent (no leakage across the batch through padding), non-contiguous inputs, empty
  batch, inputs scaled by 1000 stay finite, quantiles stay monotone, and invalid inputs are rejected
* **`test_thesis_parity.py`**: builds the model with `build_model()` from the real
  `solar_v41_thesis.py`, loads its state_dict into the reference (strict, outputs identical bit for
  bit), and checks the fused kernel against it. Run with `SOLAR_THESIS_SRC=/path/to/solar_v41_thesis.py`.
* on a GPU it also checks TF32 at batch 4096

`tools/aot_compile.py` compiles the kernel for sm_90 **without a GPU** and reports registers and spill
bytes per configuration (see "Register budget" below).

## Run it

```bash
pip install -e .[bench,test]
python -m pytest -q                                   # CPU or GPU
python tools/aot_compile.py --arch 90                 # registers / spills for H100, no GPU needed
python bench/benchmark.py --out results --precisions tf32 bf16   # skip the slow exact-fp32 build
```

On the H100 cluster:

```bash
qsub jobs/job_bench.pbs                               # tests on GPU, registers, benchmark, figures -> results_<date>.zip
```

### Benchmark on trained weights and real data

The default benchmark uses random weights and N(0,1) inputs, which is fine for timing. To also
measure error on **real forecasts**, dump a trained model and real test windows from the thesis
pipeline (inputs are label-free, so the file holds no target GHI):

```bash
python tools/patch_save_for_bench.py solar_v41_thesis.py solar_v41_thesis_dump.py
SOLARFUSE_DUMP=real_v3.pt python solar_v41_thesis_dump.py run …one v3_trf_tcn cell…
REAL=$PWD/real_v3.pt qsub jobs/job_bench.pbs
```

### What the benchmark compares

| Method | What it is |
|---|---|
| `eager` | PyTorch eval + inference_mode (includes the native TransformerEncoder fast path), fp32 |
| `eager_tf32` | same with TF32 allowed |
| `cudagraph` | eager forward captured in a CUDA graph: the strongest cheap baseline, because it removes launch overhead |
| `compile`, `compile_cg` | `torch.compile` max-autotune, without and with CUDA graphs |
| `eager_bf16` | PyTorch under `torch.autocast(bfloat16)`, the fair baseline for fused BF16 |
| `fused_ieee_wN`, `fused_tf32_wN`, `fused_bf16_wN` | this kernel: exact fp32, TF32 or BF16 tensor cores, N warps per program |
| `fused_tf32_cg`, `fused_bf16_cg` | the fastest fused config of that precision inside a CUDA graph |

Each run records median / p20 / p80 latency, samples per second, speedup over eager, extra peak
memory, **GPU kernels per forward** (torch.profiler), and max abs error against float64 PyTorch
(also as W/m², ×1000 clear-sky, an upper bound). `bench/plot.py` writes `latency_H*.png`,
`speedup.png` and `results.md`. `tools/ncu_profile.sh` captures an Nsight Compute report of both
paths (occupancy, DRAM bytes, tensor-core use).

## Laptop results: RTX 4050 Laptop GPU (sm_89, WSL2)

GPU tests pass on this card (18/18 in v0.1; the 4 TF32/BF16 tests in v0.2).

Speedup over the **faster** of PyTorch eager and CUDA-graphed PyTorch (fp32), RTX 4050 Laptop,
v0.2, 11 Dec 2026 (`results_v2`):

| hidden | batch | fused TF32 | fused BF16 | fused BF16 vs PyTorch BF16 autocast |
|---|---|---|---|---|
| 32 | 1 | 15.5x* | 19.8x* | — |
| 32 | 256 | 7.9x | 11.3x | 73x* |
| 32 | 8192 | 9.1x | 15.9x | 11.7x |
| 32 | 32768 | 8.9x | 15.2x | 11.5x |
| 64 | 1 | 3.7x | 4.8x | — |
| 64 | 256 | 5.2x | 9.2x | 30x* |
| 64 | 8192 | 7.2x | 12.9x | 9.7x |
| 64 | 32768 | 7.1x | 12.4x | 9.3x |
| 96 | 1 | 1.8x | 2.8x | — |
| 96 | 256 | 1.7x | 2.8x | 10x* |
| 96 | 8192 | 2.4x | 4.1x | 3.0x |
| 96 | 32768 | 2.3x | 4.1x | 4.6x |

\* Small-batch baselines are noisy on a laptop: PyTorch's CUDA-graph time at hidden 32, batch 1
was 236 µs in one run and 668 µs in the next, and autocast adds about 50 extra cast kernels that
dominate at small batch. Quote the batch ≥ 8192 rows.

* 1 kernel launch per forward instead of 76 to 87 (135 for PyTorch BF16 autocast).
* **Accuracy:** max abs error vs float64 is 1.4e-3 CSI for fused TF32 and **4.0e-3 for fused BF16,
  which is 3x more accurate than PyTorch's own BF16 autocast (1.3e-2)**, because the kernel keeps
  LayerNorm, softmax and the head in fp32 and only feeds bf16 to the tensor cores. 4e-3 CSI is at
  most about 4 W/m².
* **Hidden 96 went from 2.2x to 4.1x** (BF16 vs best fp32 PyTorch, batch 8192). The precision-matched
  shift change alone gave about 6 to 14% in TF32 (batch 8192: hidden 32 6387 → 5481 µs, hidden 96
  46215 → 43431 µs; the hidden-64 TF32 run was slower than in v0.1, but so was PyTorch eager
  (55 → 75 ms), which points to laptop thermals rather than the kernel).
* No intermediate activations: extra memory 2.6 MB at batch 32768, vs 0.8 to 2.3 GB for PyTorch.

v0.1 (TF32 only, 10 Dec): hidden 32 at 7.8x, hidden 64 at 6.1x, hidden 96 at 2.2x (batch 8192).

## Results (H100)

_To fill in from `results_<date>/results.md` after the first run._

| hidden | batch | eager (µs) | cudagraph (µs) | torch.compile (µs) | fused TF32 + graph (µs) | speedup |
|---|---|---|---|---|---|---|
| 64 | 1 | | | | | |
| 64 | 8192 | | | | | |
| 64 | 65536 | | | | | |

## Register budget (sm_90, from `tools/aot_compile.py`)

After the precision-matched shift change (v0.2). Registers per thread / spill bytes / shared memory:

| hidden (padded) | warps | TF32 | BF16 |
|---|---|---|---|
| 32 (32) | 4 | 150 / 0 / 8 KB | 156 / 0 / 4 KB |
| 64 (64) | 4 | 255 / 0 / 24 KB | 255 / 0 / 16 KB |
| 96 (128) | 8 | 255 / 4 / 80 KB | 255 / 0 / 64 KB |

Before the change (v0.1, TF32): hidden 32 used 255 registers and spilled 8 bytes; hidden 96 spilled
408 bytes and used 96 KB of shared memory. Fewer registers at hidden 32 means more programs per SM
(higher occupancy). The exact-fp32 (`ieee`) build still spills heavily at hidden ≥ 64 (7.5 KB at
64, 4 warps); it exists for verification only.

`FusedV3` defaults to 4 warps up to hidden 64 and 8 warps at hidden 96.

## Limitations and next steps

* **Inference only.** Training still uses PyTorch autograd. A fused backward pass is the natural
  next step (and the harder one).
* One window per program: at L = 24 a quarter of each 32-row tile is padding. Packing two windows per
  program, or L_P = 24 via a 3×8 layout, is the obvious next optimisation once the profile shows
  where time goes.
* BF16 is implemented (`precision="bf16"`); FP8 weights and Hopper-specific paths (TMA weight loads,
  wgmma on larger tiles) are not.
* Triton's CPU interpreter returns garbage for bf16 `tl.dot` (Triton 3.9). Under `TRITON_INTERPRET=1`
  the kernel uses `bf16_emulated` (operands rounded to bf16, fp32 products and accumulation, which is
  the same arithmetic); on a GPU it uses real bf16 tensor cores, covered by `test_bf16_large_batch`.
* Fixed to the thesis architecture: 2 TCN blocks (dilation 1, 2), 2 encoder layers, 4 heads, ReLU
  FFN, post-LN. `pack()` rejects anything else instead of computing something different.

## Files

| File | What it is |
|---|---|
| `solarfuse/reference.py` | PyTorch `V3TcnTrf`, the same network and parameter names as the thesis `V3(bb="tcntrf", attn=True)` |
| `solarfuse/pack.py` | weights → zero-padded, per-head-split fp32 buffers |
| `solarfuse/kernel.py` | the Triton kernel and its launcher `fused_forward` |
| `solarfuse/module.py` | `FusedV3(model)`: drop-in `nn.Module` for inference |
| `tests/` | correctness and thesis-parity tests |
| `bench/benchmark.py`, `bench/plot.py` | benchmark harness and figures |
| `jobs/job_bench.pbs` | one PBS job: GPU tests → registers → benchmark → figures → zip |
| `tools/aot_compile.py` | compile for sm_90 without a GPU; registers / spills |
| `tools/patch_save_for_bench.py` | dump trained weights + real windows from the thesis pipeline |
| `tools/ncu_profile.sh` | Nsight Compute capture |
| `WRITEUP.md` | technical write-up: problem, design, results, next steps (portfolio / interview version) |
