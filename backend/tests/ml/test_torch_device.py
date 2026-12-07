"""``torch_device.pick_device``: the one device rule of the torch model scripts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.ml.inference.torch_device import pick_device


def _torch(cuda: bool, mps: bool | None):
    """A stand-in for the torch module. ``mps=None`` is a torch without MPS."""
    backends = SimpleNamespace() if mps is None else SimpleNamespace(
        mps=SimpleNamespace(is_available=lambda: mps)
    )
    return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda), backends=backends)


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (True, True, "cuda"),
        (True, False, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
        (False, None, "cpu"),
    ],
)
def test_pick_device(cuda, mps, expected):
    assert pick_device(_torch(cuda, mps)) == expected
