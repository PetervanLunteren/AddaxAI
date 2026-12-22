"""Tests for how the app obtains its micromamba binary.

Four things are pinned here, each the cure for something that went
wrong in the field:

- Only a build downloads it. Making a manager did too, so a network that
  blocks the download broke the setup status and the setup screen never
  opened.
- One download, however many builds ask at once. They download to the
  same path, and a late one cannot overwrite the copy already running.
- An exact version, verified by checksum. `latest` let an upstream
  release reach users untested, and nothing checked the bytes.
- The version is in the path, so a bump reaches existing installs
  too: they download the new build once instead of keeping the old.
"""

import hashlib
import io
import os
import tarfile
import threading
import time
import urllib.error
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.routers import setup as setup_router
from app.ml import environment_manager
from app.ml.environment_manager import (
    MICROMAMBA_FILENAME,
    MICROMAMBA_VERSION,
    EnvironmentManager,
    _micromamba_subdir,
)


def _archive_with_binary(content: bytes) -> bytes:
    """A micromamba-shaped .tar.bz2 holding `content` as the binary."""
    member = (
        "Library/bin/micromamba.exe"
        if _micromamba_subdir().startswith("win")
        else "bin/micromamba"
    )
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:bz2") as tar:
        info = tarfile.TarInfo(member)
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def _manager_without_binary(tmp_path: Path) -> EnvironmentManager:
    """A manager whose binary is missing."""
    binary = tmp_path / "bin" / MICROMAMBA_FILENAME
    binary.parent.mkdir(parents=True)
    return EnvironmentManager(envs_dir=tmp_path / "envs", micromamba_path=binary)


def _serve(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> list[str]:
    """Answer every download with `payload`; return the URLs requested."""
    requested: list[str] = []

    def fake_urlopen(url: str, timeout: float) -> io.BytesIO:
        requested.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(environment_manager.urllib.request, "urlopen", fake_urlopen)
    return requested


def test_a_blocked_download_does_not_break_the_setup_status(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The setup screen has to open before it can show what is blocked."""
    requested: list[str] = []

    def blocked(url: str, timeout: float) -> io.BytesIO:
        requested.append(url)
        raise urllib.error.URLError("blocked")

    monkeypatch.setenv("ADDAXAI_USER_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(setup_router, "_env_manager", None)
    monkeypatch.setattr(environment_manager.urllib.request, "urlopen", blocked)

    response = client.get("/api/setup/status")

    assert response.status_code == 200
    assert response.json()["env_installed"] is False
    assert requested == []


def test_concurrent_builds_download_micromamba_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = tmp_path / "bin" / MICROMAMBA_FILENAME
    calls = 0

    def slow_download(self: EnvironmentManager) -> None:
        nonlocal calls
        calls += 1
        time.sleep(0.2)  # wide enough for every thread to see it missing
        self.micromamba_path.write_bytes(b"binary")

    monkeypatch.setattr(EnvironmentManager, "_download_micromamba", slow_download)

    def prepare_build() -> None:
        EnvironmentManager(
            envs_dir=tmp_path / "envs", micromamba_path=binary
        )._ensure_runtime_dirs()

    threads = [threading.Thread(target=prepare_build) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert calls == 1
    assert binary.read_bytes() == b"binary"


def test_a_verified_archive_installs_the_pinned_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _archive_with_binary(b"the real binary")
    monkeypatch.setitem(
        environment_manager._MICROMAMBA_SHA256,
        _micromamba_subdir(),
        hashlib.sha256(archive).hexdigest(),
    )
    requested = _serve(monkeypatch, archive)
    mgr = _manager_without_binary(tmp_path)

    mgr._download_micromamba()

    assert mgr.micromamba_path.read_bytes() == b"the real binary"
    if os.name == "posix":
        assert os.access(mgr.micromamba_path, os.X_OK)
    assert requested == [
        f"https://conda.anaconda.org/conda-forge/{_micromamba_subdir()}/"
        f"micromamba-{MICROMAMBA_VERSION}-0.tar.bz2"
    ]
    assert list(mgr.micromamba_path.parent.iterdir()) == [mgr.micromamba_path]


def test_a_download_that_fails_its_checksum_installs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, _archive_with_binary(b"tampered or truncated"))
    mgr = _manager_without_binary(tmp_path)

    with pytest.raises(RuntimeError, match="checksum"):
        mgr._download_micromamba()

    # Nothing left that a later run could mistake for an installed binary.
    assert list(mgr.micromamba_path.parent.iterdir()) == []


def test_the_binary_has_the_name_micromambas_shell_hook_requires() -> None:
    """micromamba's activation hook takes the basename of MAMBA_EXE, strips
    its last extension (`${__exe_name%.*}`) and only works when what is
    left is `micromamba` or `mamba`. Under any other name it prints
    "Error unknown MAMBA_EXE" and does not activate the env, so
    `micromamba run` and the pip step of `micromamba create` run whichever
    python is first on PATH. 0d260bb9 named the binary micromamba-2.9.0
    and broke exactly that; the version now lives in the directory."""
    assert Path(MICROMAMBA_FILENAME).stem == "micromamba"


@pytest.mark.parametrize(
    ("system", "machine", "subdir"),
    [
        ("Windows", "AMD64", "win-64"),
        ("Darwin", "arm64", "osx-arm64"),
        ("Darwin", "x86_64", "osx-64"),
        ("Linux", "x86_64", "linux-64"),
        ("Linux", "aarch64", "linux-aarch64"),
    ],
)
def test_every_supported_platform_has_a_pinned_checksum(
    monkeypatch: pytest.MonkeyPatch, system: str, machine: str, subdir: str
) -> None:
    monkeypatch.setattr(environment_manager.platform, "system", lambda: system)
    monkeypatch.setattr(environment_manager.platform, "machine", lambda: machine)
    assert _micromamba_subdir() == subdir
    assert len(environment_manager._MICROMAMBA_SHA256[subdir]) == 64
