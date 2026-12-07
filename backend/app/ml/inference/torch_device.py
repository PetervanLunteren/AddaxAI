"""
Which torch device a model script runs on: CUDA, else Apple's MPS, else CPU.

One rule for every torch model script, so the scripts cannot drift apart.
The app's GPU guard hides an unsupported CUDA device through
``CUDA_VISIBLE_DEVICES`` before a script starts, so CUDA here is always
one the installed torch can use.

The torch module is passed in rather than imported, so this file imports
without torch and the tests can hand it a stand-in. It runs inside the
model subprocesses (no ``app.*`` on the path), so it imports nothing.
"""

from __future__ import annotations

from types import ModuleType


def pick_device(torch_module: ModuleType) -> str:
    """``"cuda"``, ``"mps"`` or ``"cpu"``, the first one available."""
    if torch_module.cuda.is_available():
        return "cuda"
    backends = getattr(torch_module, "backends", None)
    mps = getattr(backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"
