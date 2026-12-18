"""MIT-licensed inference code for StarryStream v1. Model weights use the Modified MIT License."""

from starry_stream.blocks import (
    ACTIVE_BINS,
    BINS,
    COLA_SUM_W2,
    HOP,
    NFFT,
    SR,
    StreamingSTFTProcessor,
    causal_istft,
    causal_stft,
)
from starry_stream.model import (
    STATE_NAMES,
    StarryStreamSCNet,
    StarryStreamConfig,
    count_parameters,
    export_coreml_explicit,
    export_coreml_stateful,
    load_checkpoint,
)

from starry_stream.quant import (
    ProtectedW8Conv2d,
    ProtectedW8GRU,
    ProtectedW8Linear,
    is_protected_w8,
    quantize_protected_w8,
    save_protected_w8_checkpoint,
)

__version__ = "1.0.0"

__all__ = [
    "ACTIVE_BINS",
    "BINS",
    "COLA_SUM_W2",
    "HOP",
    "NFFT",
    "ProtectedW8Conv2d",
    "ProtectedW8GRU",
    "ProtectedW8Linear",
    "SR",
    "STATE_NAMES",
    "StarryStreamConfig",
    "StarryStreamSCNet",
    "StreamingSTFTProcessor",
    "__version__",
    "causal_istft",
    "causal_stft",
    "count_parameters",
    "export_coreml_explicit",
    "export_coreml_stateful",
    "is_protected_w8",
    "load_checkpoint",
    "quantize_protected_w8",
    "save_protected_w8_checkpoint",
]
