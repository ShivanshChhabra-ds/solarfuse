# One kernel instead of eighty: fusing a solar-forecasting Transformer in Triton

*Technical write-up of `solarfuse`. Numbers are from an RTX 4050 Laptop GPU (Ada, sm_89); H100
numbers follow once `jobs/job_bench.pbs` has run.*

## The model

My M.Tech thesis forecasts solar irradiance at sites with **no irradiance history** (zero-shot
transfer across 20 Indian sites). The forecaster, `v3_trf_tcn`, is deliberately small:

* input: 24 hourly steps × 26 label-free covariates (clear-sky geometry, NASA POWER meteorology)
* 1×1 conv → two causal dilated conv blocks (LayerNorm, GELU, residual)
* 2-layer Transformer encoder, 4 heads, hidden 32–96
* additive attention pooling with a target-time query, an optional satellite-image embedding,
  FiLM conditioning on target-time facts
* a probabilistic head: mean, Cauchy scale, and 19 monotone quantiles

About 100k parameters. On a GPU this kind of model is not limited by arithmetic. It is limited by
**overhead**.

## The problem: 80 kernels for a tiny network

PyTorch runs one forward pass as **76 to 87 separate GPU kernels** (counted with `torch.profiler`).
Each one reads its input tensor from GPU memory, does a small amount of maths, and writes its output
back. For a (B, 24, 64) activation that round trip costs more than the maths. At batch 1 the GPU
mostly waits for the CPU to launch the next kernel; at large batch it mostly waits for memory.

CUDA graphs remove the launch cost but not the memory traffic. `torch.compile` fuses elementwise
chains but still writes every matmul result to memory.

## The idea: keep each forecast on-chip from start to finish

`fused_v3_kernel` assigns **one forecast window to one Triton program**. The window's (24 × H)
activation tile is loaded once, and every layer, from the input conv to the 21 outputs, runs on
that tile in registers and shared memory. Weights (under 0.5 MB) are read from L2, where all
programs share them. The only memory traffic is the input window in and 21 numbers out.

## Four problems worth explaining in an interview

**1. Causal dilated convolution without register shuffles.** A conv tap needs row *t − d* of the
tile, and Triton has no cross-row shuffle. Shifting the rows by *s* is the same as multiplying by a
0/1 matrix S_s, so the whole conv becomes three small matmuls: `Σ_k S_(2−k)d · u · W_kᵀ`. The
causal zero padding falls out for free (rows before 0 do not exist in S).
A first version ran those shift matmuls in exact fp32 to avoid rounding. That turned out to be
unnecessary. S has a single 1 per row, so `S @ u` only rounds u to the matmul's input format, and
the shifted tile goes straight into another matmul of the *same* format, which would round it
anyway. Running the shift in TF32/BF16 is therefore exactly as accurate, and it removes four
fp32-FMA matmuls (and their registers) from the fast path.

**2. Odd sizes vs power-of-two tiles.** `tl.dot` needs power-of-two tiles of at least 16. The model
has H = 48 or 96, head size 12 or 24, 26 features and 24 time steps. Every weight is zero-padded
once on the host. Padding is provably exact: LayerNorm statistics divide by the real H, padded γ/β
are zero, GELU(0) = 0, so padded channels stay zero through all layers; padded time steps are masked
out of the attention and pooling softmaxes. A test checks that no information leaks between batch
rows through the padding.

**3. Register pressure.** The compile-time check (`tools/aot_compile.py`, ptxas without a GPU) showed
255 registers per thread and spills in the exact-fp32 build. Two rewrites helped: the FFN's (24 × 2H)
hidden layer is computed in 32-wide slices and accumulated directly into the output, and the
pooling projection `a_o(Σ_t α_t e_t)` (an H × H matvec held in registers) is rewritten as
`Σ_t α_t (e_t · a_oᵀ)`, one tensor-core matmul on the tile.

**4. Proving it is the same model.** The thesis code zero-initialises FiLM, the pooling output and
the positional embedding, so a broken FiLM path would still pass a naive test. Every test randomises
*all* parameters and compares against a float64 PyTorch run. A parity test builds the network with
`build_model()` from the real thesis file and checks that its trained weights load into the reference
and give bit-identical outputs.

## Results (RTX 4050 Laptop)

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

## BF16 mode

`precision="bf16"` stores matmul weights in bfloat16 and feeds bf16 operands to the tensor cores,
with fp32 accumulation and fp32 LayerNorm, softmax and head. That halves weight bytes and operand
registers and doubles the peak tensor-core rate relative to TF32. It is the main reason hidden 96
went from 2.2x to 4.1x. Compared fairly with PyTorch's own BF16 mode (`torch.autocast`), the fused
kernel is 3x to 12x faster at large batch **and 3x more accurate**, because autocast also runs
LayerNorm-adjacent and elementwise work in reduced precision and launches about 50 extra cast
kernels.

## What I would do next

* A fused **backward** pass, so training gets the same benefit (the harder half: weight gradients
  need a reduction across programs).
* Packing several windows per program, so the 24-step tile stops wasting 8 of its 32 rows.
* Hopper-specific paths on the H100 (TMA weight loads, wgmma on larger tiles) and FP8 weights.

## Reproduce

```bash
pip install -e .[bench,test]
python -m pytest -q                                       # CPU (Triton interpreter) or GPU
python tools/aot_compile.py --arch 90                     # registers / spills, no GPU needed
python bench/benchmark.py --out results --precisions tf32 bf16
python bench/plot.py results/results.csv
```
