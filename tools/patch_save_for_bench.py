"""Make the thesis pipeline dump trained v3_trf_tcn weights + real input windows for the benchmark.

Patches a COPY of solar_v41_thesis.py (the original is never changed, same convention as the
patch_v41_*.py scripts). The copy behaves identically unless SOLARFUSE_DUMP is set; then the first
time predict() runs a v3_trf_tcn model it writes one file and never again:

    SOLARFUSE_DUMP=real_v3.pt python solar_v41_thesis_dump.py run ... (one cell, as in job_thesis.pbs)

File contents: state_dict, X (up to 65536 real test windows, float32, (N, 24, F)), IM (satellite
frames for up to 4096 windows when the model uses images, else None), meta.
Target GHI is not in X (the thesis inputs are label-free), so the file holds no test labels.

    python tools/patch_save_for_bench.py solar_v41_thesis.py solar_v41_thesis_dump.py
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()
anchor = '    chunk = 256 if getattr(imf, "uses_images", False) else 8192\n'
assert s.count(anchor) == 1, f"anchor found {s.count(anchor)} times in predict(); expected 1"
s = s.replace(anchor, anchor + '''    _dump = os.environ.get("SOLARFUSE_DUMP")
    if _dump and getattr(m, "bb", None) == "tcntrf" and getattr(m, "attn", False) and not os.path.exists(_dump):
        import torch as _t
        _n = min(len(X), 65536); _ni = min(_n, 4096)
        _im = None
        if getattr(imf, "uses_images", False):
            with _t.no_grad(): _im = _t.cat([imf(I[i:i + 256]).float().cpu() for i in range(0, _ni, 256)])
        _t.save(dict(state_dict={k: v.detach().cpu() for k, v in m.state_dict().items()},
                     X=_t.as_tensor(X[:_n]).float().cpu(), IM=_im,
                     meta=dict(n=_n, shape=list(X.shape), source="solar_v41_thesis predict()")), _dump + ".tmp")
        os.replace(_dump + ".tmp", _dump); print(f"[solarfuse] wrote {_dump}: {_n} windows", flush=True)
''')
open(dst, "w", encoding="utf-8", newline="\n").write(s)
print(f"wrote {dst} (dumps on SOLARFUSE_DUMP=path)")
