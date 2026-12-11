"""Figures and a Markdown table from results.csv.

    python bench/plot.py results/results.csv --out results/

Writes latency_H<h>.png (latency vs batch, log-log, one line per method), speedup.png
(speedup over eager PyTorch at each batch size, one line per hidden size) and results.md.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

# fixed categorical order (colour follows the method, never its rank)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
SHOW = [("eager", "PyTorch eager"), ("cudagraph", "PyTorch + CUDA graph"), ("compile_cg", "torch.compile (max-autotune)"),
        ("fused_ieee", "Fused, fp32"), ("fused_tf32", "Fused, TF32"), ("fused_bf16", "Fused, BF16")]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def best_of(df, prefix):
    """Fastest warp setting per (hidden, batch) for fused_<prec>_w* methods."""
    sub = df[df.method.str.match(prefix + r"_w\d+$")]
    if sub.empty:
        return sub
    idx = sub.groupby(["hidden", "batch"]).ms_p50.idxmin()
    return sub.loc[idx].assign(method=prefix)


def tidy(df):
    keep = df[df.method.isin(["eager", "cudagraph", "compile_cg", "fused_tf32_cg", "fused_bf16_cg", "eager_tf32", "eager_bf16", "compile"])]
    return pd.concat([keep, best_of(df, "fused_ieee"), best_of(df, "fused_tf32"), best_of(df, "fused_bf16")], ignore_index=True)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.dirname(a.csv) or "."
    df = tidy(pd.read_csv(a.csv))
    gpu = df.gpu.iloc[0]
    for H, d in df.groupby("hidden"):
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
        for i, (m, label) in enumerate(SHOW):
            s = d[d.method == m].sort_values("batch")
            if s.empty:
                continue
            ax.plot(s.batch, s.ms_p50 * 1e3, color=SERIES[i], lw=2, marker="o", ms=4, label=label)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("batch size (forecast windows)", color=INK, fontsize=9)
        ax.set_ylabel("latency per forward pass (µs, median)", color=INK, fontsize=9)
        ax.set_title(f"v3_trf_tcn forward latency, hidden={H}, {gpu}", color=INK, fontsize=10, loc="left")
        style(ax); ax.legend(frameon=False, fontsize=8, labelcolor=INK)
        fig.tight_layout(); fig.savefig(os.path.join(out, f"latency_H{H}.png")); plt.close(fig)

    piv = df.pivot_table(index=["hidden", "batch"], columns="method", values="ms_p50")
    best_pt = piv[[c for c in ("eager", "cudagraph") if c in piv]].min(axis=1)
    fused_cols = [c for c in ("fused_tf32", "fused_bf16") if c in piv]
    if fused_cols:
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
        i = 0
        for H in sorted(piv.index.get_level_values(0).unique()):
            for c, ls in zip(fused_cols, ("-", "--")):
                s_ = (best_pt / piv[c]).xs(H, level=0).dropna()
                ax.plot(s_.index, s_.values, color=SERIES[i % len(SERIES)], lw=2, ls=ls, marker="o", ms=4,
                        label=f"hidden={H}, {c.split('_')[1].upper()}")
            i += 1
        ax.axhline(1.0, color=INK2, lw=1, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("batch size (forecast windows)", color=INK, fontsize=9)
        ax.set_ylabel("speedup over the faster of eager / CUDA graph (x)", color=INK, fontsize=9)
        ax.set_title(f"Fused kernel vs best PyTorch, {gpu}", color=INK, fontsize=10, loc="left")
        style(ax); ax.legend(frameon=False, fontsize=7, labelcolor=INK, ncol=2, loc="best")
        fig.tight_layout(); fig.savefig(os.path.join(out, "speedup.png")); plt.close(fig)

    t = df.pivot_table(index=["hidden", "batch"], columns="method", values="ms_p50")
    t = (t * 1e3).round(1)
    cols = [m for m, _ in SHOW if m in t.columns]
    t = t[cols]
    bp = t[[c for c in ("eager", "cudagraph") if c in t]].min(axis=1)
    for c in ("fused_tf32", "fused_bf16"):
        if c in t:
            t[f"{c} vs best PyTorch"] = (bp / t[c]).round(2)
    err = df.pivot_table(index="method", values="max_abs_err", aggfunc="max")
    kern = df.pivot_table(index="method", values="kernels_per_forward", aggfunc="median")
    with open(os.path.join(out, "results.md"), "w") as f:
        f.write(f"# Results on {gpu}\n\nMedian latency in microseconds per forward pass.\n\n")
        f.write(t.to_markdown() + "\n\n## Max abs error vs float64 PyTorch (CSI units), kernels per forward\n\n")
        f.write(err.join(kern).to_markdown() + "\n")
    print(f"wrote figures and results.md to {out}")


if __name__ == "__main__":
    main()
