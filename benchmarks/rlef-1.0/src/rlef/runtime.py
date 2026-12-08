"""Initialize numerical runtime once, without any external benchmark package."""

import os

_ready = False


def initialize():
    global _ready
    if _ready:
        return
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    os.environ.setdefault("MKL_THREADING_LAYER", "sequential")
    import torch

    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    _ready = True
