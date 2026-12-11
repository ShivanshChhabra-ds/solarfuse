"""solarfuse: the v3_trf_tcn solar forecaster's forward pass as a single Triton kernel."""
from .reference import V3TcnTrf, randomize_, model_from_state_dict
from .pack import pack, Packed
from .kernel import fused_forward
from .module import FusedV3

__all__ = ["V3TcnTrf", "randomize_", "model_from_state_dict", "pack", "Packed", "fused_forward", "FusedV3"]
__version__ = "0.2.0"
