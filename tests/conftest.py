"""Without a GPU, run every kernel through Triton's CPU interpreter (same kernel source, numpy backend).
TRITON_INTERPRET must be set before triton is imported."""
import os
import sys

if not os.environ.get("TRITON_INTERPRET"):
    try:
        import torch
        if not torch.cuda.is_available():
            os.environ["TRITON_INTERPRET"] = "1"
    except ImportError:
        pass
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
