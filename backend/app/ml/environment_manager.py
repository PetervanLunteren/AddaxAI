"""
Micromamba environment manager with static YAML-based environments.

Based on proven patterns from streamlit-AddaxAI.
Reads environment.yml files from backend/app/ml/envs/{env_name}/{platform}/.

Following DEVELOPERS.md principles:
- Crash early if setup fails
- Explicit error messages
- Type hints everywhere
"""

import hashlib
import io
import os
import platform
import re
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.request
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

from app.core.config import get_settings
from app.core.job_cancellation import JobCancelledError, is_cancel_requested
from app.core.logging_config import get_logger
from app.core.progress_text import progress_text
from app.ml.schemas.model_manifest import ModelManifest
from app.utils.fs_remove import safe_rmtree
from app.utils.subprocess_env import clean_python_env
from app.utils.subprocess_runner import log_subprocess_failure, stream_with_tail

logger = get_logger(__name__)

# The environment recipes this build ships: one directory per env, a
# YAML per platform inside it. Not to be confused with
# `EnvironmentManager.envs_dir`, which is where envs are *installed* in
# the user's data directory. PyInstaller copies the whole `app` tree, so
# this resolves the same way frozen as in a checkout.
ENV_RECIPES_DIR = Path(__file__).parent / "envs"


def shipped_env_names() -> list[str]:
    """The envs this build carries, read off the bundled recipes.

    Derived rather than listed, because a hand-written copy of this went
    stale silently: the only reader is the "your environment is out of
    date" notice, so an env missing from the list is simply never checked
    and nothing anywhere complains.
    """
    if not ENV_RECIPES_DIR.is_dir():
        return []
    return sorted(p.name for p in ENV_RECIPES_DIR.iterdir() if p.is_dir())


# Hidden filename used to record which bundled YAML hash an env was
# built from. Lives inside the env directory so it gets removed
# automatically when the env is deleted via _safe_rmtree. Drift
# detection compares this to the current bundled YAML hash.
ENV_YAML_SHA_FILENAME = ".addaxai-yaml-sha256"

# Boot probe run by _validate_env. Imports the stdlib C extension
# modules, which live as individual .pyd files in the env's DLLs
# directory on Windows and are what antivirus quarantines file by
# file. Plain `import sys` boots fine without them, so it misses
# exactly this corruption. Keep the list to stdlib only: every module
# here must exist in every env on every platform, or a healthy env
# reports broken and gets wiped.
_BOOT_PROBE_SCRIPT = (
    "import encodings, select, unicodedata, ssl, ctypes, socket, zlib, hashlib"
)

# Pause before the probe's second try. Long enough for whatever tripped
# the first one to pass, and only ever paid after a failure.
_BOOT_PROBE_RETRY_PAUSE_SECONDS = 1.0


class TlsRevocationCheckError(RuntimeError):
    """Windows could not check certificate revocation for a download server.

    Raised instead of the generic build failure so the API can offer the
    user the one thing that helps, rather than showing them a wall of
    micromamba output they cannot act on.
    """


class NonAsciiPathError(RuntimeError):
    """The data folder path holds a character micromamba cannot open on Windows.

    micromamba converts its command line to UTF-8 and checks that the
    spec file exists through the wide Windows API, which passes. It then
    hands the UTF-8 path to yaml-cpp's LoadFile, which opens it through
    the narrow C runtime, and that decodes the bytes in the ANSI code
    page: an "ñ" becomes "Ã±", the open fails, and libmamba dies with
    "YAML error in spec file" followed by yaml-cpp's "bad file". Every
    later step would have taken the wide path, so this is the one place
    the build breaks (libmamba 2.9.0, api/install.cpp, read_yaml_file).
    A Windows user folder with an ñ hit it at the first setup step
    (beta report 2026-10-23). Raised instead of the generic build
    failure so the user is told to move the data folder rather than
    shown a YAML error about a file that is fine.
    """


# schannel's two "I could not check revocation" verdicts. 0x80092012 is
# what a network that inspects TLS produces: it re-signs traffic with its
# own certificate authority, and those certificates carry no CRL or OCSP
# pointer, so there is nothing to check. 0x80092013 is a real revocation
# server that could not be reached. Same cause from the user's side and
# the same fix, so one rule covers both.
_REVOCATION_MARKERS = (
    "CRYPT_E_NO_REVOCATION_CHECK",
    "CRYPT_E_REVOCATION_OFFLINE",
)

# Written by the user from the setup screen to accept environment builds
# without a revocation check. A file rather than a parameter because all
# four build sites then honour it (setup wizard, drift rebuild, model
# prepare and the headless --setup CLI) with nothing threaded through.
# Lives next to the other markers in the user data dir.
REVOCATION_MARKER_FILENAME = ".allow-no-revocation-check"

_REVOCATION_MARKER_NOTE = """\
AddaxAI skips the certificate revocation check when it builds analysis
environments, because this network blocks that check.

Certificates are still verified: the issuing authority, the host name and
the expiry date are all checked as usual. Only the question "has this
certificate been revoked?" is skipped.

Created {created} from the AddaxAI setup screen.
Delete this file to restore the default.
"""


# Waits between attempts to move a finished environment into place. On
# Windows the rename fails with WinError 5 while another process holds a
# handle on any file inside, and right after a build writes thousands of
# fresh binaries that is almost always the antivirus still scanning them.
# Those handles release within seconds, so a short wait rescues the whole
# 10-30 minute build. ~30 s total; a lock that survives that is a real
# configuration problem no amount of waiting fixes.
_RENAME_WAITS = (1, 2, 4, 8, 15)


def _rename_with_retries(
    src: Path,
    dst: Path,
    what: str = "move the finished environment into place",
) -> None:
    """Rename src to dst, waiting out transient Windows file locks.

    Retries PermissionError only: that is what an antivirus-held handle
    raises. Any other error (target exists, source gone) is a different
    bug and fails immediately. `what` names the move in the log and in
    the error the user sees.
    """
    attempts = len(_RENAME_WAITS) + 1
    for attempt, wait in enumerate(_RENAME_WAITS, start=1):
        try:
            src.rename(dst)
            return
        except PermissionError as e:
            logger.warning(
                f"Attempt {attempt}/{attempts} to {what} ({src}) "
                f"was refused ({e}); retrying in {wait}s"
            )
            time.sleep(wait)
    try:
        src.rename(dst)
    except PermissionError as e:
        raise RuntimeError(
            f"Windows refused to {what}, even after {attempts} attempts "
            f"over {sum(_RENAME_WAITS)} seconds ({e}). Another program is "
            f"holding files in that folder: a running analysis, a second "
            f"AddaxAI window, or the antivirus. Wait for running analyses "
            f"to finish and try again. If it keeps happening, add an "
            f"antivirus exclusion for the AddaxAI folder in your user "
            f"profile, or ask your IT department to."
        ) from e


def revocation_marker_path() -> Path:
    """Absolute path of the opt-out marker, whether or not it exists."""
    return get_settings().user_data_dir / REVOCATION_MARKER_FILENAME


def revocation_skip_allowed() -> bool:
    """True when the user has accepted builds without a revocation check."""
    return revocation_marker_path().is_file()


def allow_revocation_skip() -> Path:
    """Record the user's opt-out. Idempotent, rewritten on every call.

    The file explains itself so an administrator who finds it needs no
    other source to understand what it does and how to undo it.
    """
    marker = revocation_marker_path()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        _REVOCATION_MARKER_NOTE.format(
            created=datetime.now(UTC).strftime("%Y-%m-%d")
        ),
        encoding="utf-8",
    )
    logger.warning(
        f"Certificate revocation checks disabled for environment builds "
        f"by user request; marker written to {marker}"
    )
    return marker


def is_revocation_failure(output_lines: list[str]) -> bool:
    """True when micromamba failed because revocation could not be checked."""
    return any(
        marker in line
        for line in output_lines
        for marker in _REVOCATION_MARKERS
    )


# yaml-cpp's verdict when the spec file could not be opened at all, as
# opposed to a parse error inside it. libmamba prints it as the final
# "critical libmamba bad file: <path>" line.
_SPEC_OPEN_FAILED_MARKER = "bad file"


def is_non_ascii_path_failure(output_lines: list[str], spec_path: Path) -> bool:
    """True when micromamba could not open the spec file because its path
    holds a character outside ASCII (see NonAsciiPathError).

    Windows only in practice: on POSIX the narrow open takes the UTF-8
    bytes as they are and works, so the caller gates on the platform.
    The marker is required as well as the path, so a build on a machine
    that runs in UTF-8 mode, where the open succeeds, still reports
    whatever actually failed.
    """
    if str(spec_path).isascii():
        return False
    return any(_SPEC_OPEN_FAILED_MARKER in line for line in output_lines)


def hash_yaml_file(yaml_path: Path) -> str:
    """
    Full byte-level SHA-256 of an environment.yml. Comments and
    formatting count: any meaningful edit changes the bytes and we'd
    rather over-trigger a rebuild than miss one.
    """
    return hashlib.sha256(yaml_path.read_bytes()).hexdigest()


# Pre-conda baseline: matches the explicit "Starting package installation"
# preset emitted just before micromamba spawns. The bar must never visibly
# slide back to 0 while the resolve phase loads the package index, which
# can take 20-60 s on a cold cache or slow mirror.
ENV_PROGRESS_FLOOR = 0.10


# Wheels shipped inside the app, next to this module so PyInstaller's
# ('app', 'app') tree copy carries them and `Path(__file__).parent`
# finds them from source and frozen alike. See pip-wheels/README.md.
BUNDLED_WHEELS_DIR = Path(__file__).resolve().parent / "pip-wheels"

# The URL the env YAMLs pin the wheel by. Kept in the YAMLs because it
# records where the file came from; never fetched.
_WHEEL_URL_PREFIX = (
    "https://huggingface.co/Addax-Data-Science/pip-wheels/resolve/main/"
)

_WHEEL_REF_RE = re.compile(re.escape(_WHEEL_URL_PREFIX) + r"([^\s#]+)")


def substitute_bundled_wheels(yaml_text: str, wheels_dir: Path) -> str:
    """
    Point the env YAML's pinned wheels at the copies shipped in the app.

    pip has no index configuration that can redirect a direct-URL
    requirement: --index-url, --extra-index-url and --find-links only
    affect index resolution, so `name @ https://...` is always fetched
    literally. On a network that blocks the host, that single line fails
    the whole env build and nothing the user configures can help. That is
    what stopped setup in mainland China, where hf-mirror.com answers
    /resolve/ with a redirect back to the blocked huggingface.co.
    Shipping the wheel removes the download on every platform.

    The URL stays in the YAML, so the #sha256= fragment survives the
    rewrite and pip verifies the local copy against it.
    """
    missing = sorted(
        name
        for name in set(_WHEEL_REF_RE.findall(yaml_text))
        if not (wheels_dir / name).is_file()
    )
    if missing:
        raise FileNotFoundError(
            f"Bundled wheel(s) missing from {wheels_dir}: "
            f"{', '.join(missing)}. The build is incomplete."
        )
    return yaml_text.replace(_WHEEL_URL_PREFIX, wheels_dir.as_uri() + "/")


# The PyTorch wheel index the env YAMLs pin, minus the CUDA suffix, so
# one replacement covers both the cu128 and cu118 lines.
_PYTORCH_INDEX_PREFIX = "https://download.pytorch.org/whl/"


def substitute_pytorch_index(yaml_text: str, index_url: str | None) -> str:
    """
    Point the YAML's PyTorch index at a mirror.

    pip treats every index equally and picks whichever candidate it
    likes, so a mirror added through pip.ini competes with the
    download.pytorch.org entry in the YAML rather than replacing it. A
    user in mainland China can configure a fast mirror correctly and
    still be served the 3.4 GB torch wheel from the slow origin, and
    nothing on their side can remove our entry. Replacing it here is the
    only way to take the origin out of the running.

    No mirror configured leaves the text untouched.
    """
    if not index_url:
        return yaml_text
    return yaml_text.replace(
        _PYTORCH_INDEX_PREFIX, index_url.rstrip("/") + "/"
    )


def parse_micromamba_progress(
    line: str,
    current_progress: float,
    *,
    conda_start: float,
    conda_end: float,
    pip_start: float,
    pip_end: float,
) -> tuple[float, str]:
    """Map a line of micromamba verbose stderr to a (progress, caption).

    Progress is monotonically non-decreasing: every checkpoint uses
    max() against the caller's `current_progress`, so phases that
    re-emit older patterns never make the bar slide backwards.

    Caption is user-friendly when the line matches a known phase, and
    falls back to a truncated copy of the raw line otherwise (so the
    user always sees text changing under the bar, even on unrecognised
    phases). Returned alongside progress so callers don't have to
    re-match.

    Pattern order matters: more specific patterns come first. Phase
    progressions are roughly:
      resolve (1-5%) -> conda download/link (5%-conda_end) -> pip (conda_end-95%).
    """
    pip_range = pip_end - pip_start
    lower = line.lower()

    # Resolve phase. Each step is cheap individually but the sum can
    # easily stretch past a minute on cold caches. We move the bar by
    # ~1% at each, so the user sees forward motion even before any
    # actual package download has begun.
    if "searching index cache" in lower:
        return (
            max(current_progress, 0.01),
            progress_text("environment.index", "Loading package index..."),
        )
    if "fetch shard index" in lower:
        return (
            max(current_progress, 0.02),
            progress_text("environment.index", "Loading package index..."),
        )
    if "parsing packages" in lower:
        return (
            max(current_progress, 0.03),
            progress_text("environment.resolve", "Resolving dependencies..."),
        )
    if "resolving environment" in lower:
        return (
            max(current_progress, 0.04),
            progress_text("environment.resolve", "Resolving dependencies..."),
        )

    # Conda download / link phase.
    if "transaction" in lower and "starting" not in lower:
        return (
            max(current_progress, conda_start),
            progress_text("environment.downloadPackages", "Downloading packages..."),
        )
    if "using cache" in lower:
        # Older event: package weights were already cached, conda is
        # reusing them. Tiny lift between resolve and transaction.
        return (
            max(current_progress, conda_start * 0.5),
            progress_text("environment.downloadPackages", "Downloading packages..."),
        )
    if line.startswith("Linking "):
        midpoint = conda_start + (conda_end - conda_start) * 0.5
        return (
            max(current_progress, midpoint),
            progress_text("environment.installPackages", "Installing packages..."),
        )
    if "transaction finished" in lower:
        return (
            max(current_progress, conda_end),
            progress_text("environment.condaDone", "Conda packages installed"),
        )

    # Pip phase.
    if "installing pip packages" in lower:
        return (
            max(current_progress, pip_start),
            progress_text("environment.installPython", "Installing Python packages..."),
        )
    if line.startswith("Collecting "):
        return (
            max(current_progress, pip_start + pip_range * 0.3),
            progress_text("environment.downloadPython", "Downloading Python packages..."),
        )
    if "installing collected packages" in lower:
        return (
            max(current_progress, pip_start + pip_range * 0.7),
            progress_text("environment.installPython", "Installing Python packages..."),
        )
    if line.startswith("Successfully installed"):
        return (
            max(current_progress, 0.95),
            progress_text("environment.pythonDone", "Python packages installed"),
        )

    # pip's raw progress bar: "Progress <done> of <total>", in bytes.
    # The bar itself does not move here, because these numbers describe
    # one file out of many and there is no total to scale against. The
    # caption is what matters: a number that changes every few seconds
    # is the difference between "slow" and "frozen" for the one file
    # that takes an hour.
    if line.startswith("Progress ") and " of " in line:
        done_text, _, total_text = line[len("Progress "):].partition(" of ")
        try:
            done, total = int(done_text), int(total_text)
        except ValueError:
            return current_progress, line[:80]
        if total >= 1_048_576:
            return (
                current_progress,
                f"Downloading Python packages "
                f"({done // 1_048_576} MB of {total // 1_048_576} MB)",
            )
        return current_progress, "Downloading Python packages..."

    # Byte-compiling installed packages: the last conda link step. It goes
    # silent for a stretch with no per-file output, so without this the bar
    # freezes on a raw "libmamba Waiting for pyc compilation" line and looks
    # stuck (the beta report). We pass --no-pyc so this normally does not run,
    # but keep the caption as a safety net for builds / pip that still compile.
    if "pyc" in lower:
        finishing = conda_start + (conda_end - conda_start) * 0.85
        return (
            max(current_progress, finishing),
            progress_text(
                "environment.compile",
                "Finishing install, compiling files (can take a few minutes)...",
            ),
        )

    # No known phase: leave progress alone, show the raw line so the
    # user still sees activity. Truncated so a 500-char libmamba diag
    # line doesn't blow up the dialog.
    return current_progress, line[:80]


# micromamba is pinned, never `latest`: an upstream release must not reach
# users before it has been tested here. The binary lives in bin/<version>/,
# so bumping the version makes every install, old or new, download the new
# build once. The version goes in the directory, never the filename:
# micromamba's activation hook only works when the binary is called exactly
# micromamba (see MICROMAMBA_FILENAME). Each hash is the sha256 of the
# conda-forge archive (listed per platform at
# https://api.anaconda.org/package/conda-forge/micromamba/files). To bump:
# change the version and the build number, and replace all five hashes.
MICROMAMBA_VERSION = "2.9.0"
_MICROMAMBA_BUILD = "0"
_MICROMAMBA_SHA256 = {
    "win-64": "97a336f4ab794bd96a6a4da5e6ed63e75a1d31830414a182419b23d3b36f3fe0",
    "osx-arm64": "500f5074feb8d02c4296ef9921c3650ed2874171805a9fbb8fbb53896433646b",
    "osx-64": "0426ecdc41636d369f57b8fe6acbf4385a69eca45b56d9ee7d3a840a9965d44f",
    "linux-64": "8761c382127e6363bd9e0a2451aa3ef90d071a79133f736e2f759a3bf13040dd",
    "linux-aarch64": "e705ffeed90ce0659eb546e4b1e1028c9eaf0bc9cc854867b19ac5ce0ba5852f",
}
# Exactly this name. micromamba's shell hook takes the basename of
# MAMBA_EXE minus its extension and does nothing for anything other than
# `micromamba` or `mamba`, so `micromamba run`, and the pip step of
# `micromamba create`, then use whichever python is first on PATH.
MICROMAMBA_FILENAME = "micromamba.exe" if platform.system() == "Windows" else "micromamba"

# Microsoft's C++ runtime, copied next to micromamba.exe on Windows. The
# Windows micromamba loads msvcp140.dll and vcruntime140(_1).dll from the
# machine and is built with toolset 14.44; an msvcp140.dll older than 14.40
# makes it die at start-up with 0xC0000005 and no output (std::mutex). That
# is the crash users on 7.11.0 to 7.13.0 hit at the first setup step. Our
# own backend ships no msvcp140.dll, so the machine's copy decided. Windows
# looks in the program's directory first, so these win. See
# vc-runtime/README.md for where they come from.
VC_RUNTIME_DIR = Path(__file__).resolve().parent / "vc-runtime"
VC_RUNTIME_DLLS = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")


def _micromamba_subdir() -> str:
    """The conda platform name of the micromamba build for this machine."""
    system, machine = platform.system(), platform.machine()
    if system == "Windows":
        return "win-64"
    if system == "Darwin":
        return "osx-arm64" if machine == "arm64" else "osx-64"
    if system == "Linux":
        return "linux-aarch64" if machine == "aarch64" else "linux-64"
    raise RuntimeError(
        f"Unsupported platform: {system} {machine}. Please install micromamba manually."
    )


class EnvironmentManager:
    """
    Manages micromamba environments using static YAML files.

    Environments are defined in backend/app/ml/envs/{env_name}/{platform}/environment.yml
    and created in ~/AddaxAI/envs/env-{env_name}/
    """

    # Class-level so the locks are shared across every `EnvironmentManager`
    # instance in the process. Two callers (e.g. the setup install-env
    # path and the per-model prepare path) used to race on
    # `.<env>.tmp/` because they constructed their own managers; now they
    # serialise on the same per-env lock no matter who owns the instance.
    _env_locks: ClassVar[dict[str, threading.Lock]] = {}
    _env_locks_registry_lock: ClassVar[threading.Lock] = threading.Lock()

    # Builds of two different envs can run at the same time, and both need
    # micromamba. Without the lock both download it to the same path, and
    # the late one fails, unable to overwrite the copy already running.
    _micromamba_lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def _env_build_lock(cls, env_name: str) -> threading.Lock:
        """Return the (lazily-created) lock that gates builds of `env_name`."""
        with cls._env_locks_registry_lock:
            lock = cls._env_locks.get(env_name)
            if lock is None:
                lock = threading.Lock()
                cls._env_locks[env_name] = lock
            return lock

    def __init__(self, envs_dir: Path | None = None, micromamba_path: Path | None = None):
        """
        Initialize environment manager.

        Args:
            envs_dir: Directory to store environments (default: <user data dir>/envs)
            micromamba_path: Path to micromamba binary
                (default: <user data dir>/bin/<MICROMAMBA_VERSION>/<MICROMAMBA_FILENAME>)
        """
        user_data_dir = get_settings().user_data_dir
        self.envs_dir = envs_dir or (user_data_dir / "envs")
        self.micromamba_path = micromamba_path or (
            user_data_dir / "bin" / MICROMAMBA_VERSION / MICROMAMBA_FILENAME
        )
        # micromamba's own cache (packages and package index). Inside the
        # app's data dir so a reinstall or Reset starts truly clean; see
        # MAMBA_ROOT_PREFIX in _create_env.
        self.mamba_root_prefix = user_data_dir / "mamba"

    def _ensure_runtime_dirs(self) -> None:
        """
        Make sure everything an env build needs on disk actually exists,
        micromamba included. Called before every build, so it also heals a
        `~/AddaxAI/bin` or `~/AddaxAI/envs` that got wiped underneath us
        (Reset application, antivirus quarantine, manual rm).

        Never call it from the constructor: a manager is also made to only
        look at envs, and a network that blocks the download then broke the
        setup status, so the setup screen never opened (2026-12-21).
        """
        self.envs_dir.mkdir(parents=True, exist_ok=True)
        self.micromamba_path.parent.mkdir(parents=True, exist_ok=True)
        with self._micromamba_lock:
            if not self.micromamba_path.exists():
                logger.info("Micromamba not found, downloading...")
                self._download_micromamba()
            if platform.system() == "Windows":
                self._install_vc_runtime()

    def _install_vc_runtime(self) -> None:
        """Copy the shipped C++ runtime next to micromamba.exe (see
        VC_RUNTIME_DLLS). Each file is copied under a temporary name and
        renamed into place, so a half-written DLL never counts as present."""
        for name in VC_RUNTIME_DLLS:
            target = self.micromamba_path.parent / name
            if target.exists():
                continue
            partial = target.with_name(name + ".copy")
            shutil.copyfile(VC_RUNTIME_DIR / name, partial)
            os.replace(partial, target)
            logger.info(f"Installed {name} next to micromamba")

    def _download_micromamba(self) -> None:
        """Download the pinned micromamba build and install it atomically.

        The binary is written next to its final path and renamed into
        place only once it is complete, so a download that dies half way
        never leaves a file that counts as installed.
        """
        subdir = _micromamba_subdir()
        # Straight from the host the packages come from too, so a locked-down
        # network has one address less to allow.
        url = (
            f"https://conda.anaconda.org/conda-forge/{subdir}/"
            f"micromamba-{MICROMAMBA_VERSION}-{_MICROMAMBA_BUILD}.tar.bz2"
        )
        member = "Library/bin/micromamba.exe" if subdir.startswith("win") else "bin/micromamba"
        partial = self.micromamba_path.with_name(self.micromamba_path.name + ".download")
        logger.info(f"Downloading micromamba {MICROMAMBA_VERSION} from {url}")

        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                archive = response.read()
            logger.info(f"Downloaded {len(archive)} bytes")

            digest = hashlib.sha256(archive).hexdigest()
            if digest != _MICROMAMBA_SHA256[subdir]:
                raise RuntimeError(
                    f"the download does not match the checksum of micromamba "
                    f"{MICROMAMBA_VERSION} for {subdir} (got sha256 {digest}), "
                    f"so it was cut off or altered on the way"
                )

            with tarfile.open(fileobj=io.BytesIO(archive), mode="r:bz2") as tar:
                extracted = tar.extractfile(member)
                if extracted is None:
                    raise RuntimeError(f"{member} in the archive is not a file")
                partial.write_bytes(extracted.read())

            partial.chmod(0o755)
            os.replace(partial, self.micromamba_path)
            logger.info(f"Micromamba installed successfully at {self.micromamba_path}")

        except Exception as e:
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to download micromamba from {url}: {e}") from e

    def get_env_yaml_path(self, env_name: str) -> Path:
        """
        Get path to environment YAML file for current platform.

        Args:
            env_name: Environment name (e.g., "megadetector", "pytorch-classifier")

        Returns:
            Path to environment.yml file

        Raises:
            FileNotFoundError: If environment YAML not found
        """
        # Determine platform directory
        system = platform.system().lower()
        if system == "darwin":
            platform_dir = "darwin"
        elif system == "linux":
            platform_dir = "linux"
        elif system == "windows":
            platform_dir = "windows"
        else:
            raise RuntimeError(f"Unsupported platform: {system}")

        # backend/app/ml/envs/{env_name}/{platform}/environment.yml
        yaml_path = ENV_RECIPES_DIR / env_name / platform_dir / "environment.yml"

        if not yaml_path.exists():
            raise FileNotFoundError(
                f"Environment YAML not found: {yaml_path}\n"
                f"Expected location: backend/app/ml/envs/{env_name}/{platform_dir}/environment.yml"
            )

        return yaml_path

    def get_or_create_env(
        self,
        manifest: ModelManifest,
        progress_callback: Callable[[str, float], None] | None = None,
        job_id: str | None = None,
    ) -> Path:
        """
        Get existing environment or create new one from YAML.

        Args:
            manifest: Model manifest with env name
            progress_callback: Optional callback function(message: str, progress: float)
            job_id: Optional cancellation key. When set, the micromamba
                subprocess is killable via `request_cancel(job_id)` and a
                cancel mid-build raises `JobCancelledError`. None for the
                non-cancellable callers (first-run setup, drift rebuild).

        Returns:
            Path to environment directory

        Raises:
            RuntimeError: If environment creation fails
            JobCancelledError: If the build was cancelled via job_id
            FileNotFoundError: If environment YAML not found
        """
        env_name = f"env-{manifest.env}"
        env_path = self.envs_dir / env_name

        # Cheap fast-path before we touch the lock: if the env is
        # already complete, no build is needed regardless of who else
        # might be working on a different env.
        if env_path.exists() and self._validate_env(env_path):
            logger.info(f"Using existing environment: {env_name}")
            return env_path

        # Serialise concurrent builds of the same env. Two pathways
        # (`/api/setup/install-env` and `/api/ml/models/{id}/prepare`)
        # used to race on `.{env_name}.tmp/` because they each created
        # their own `EnvironmentManager`; the lock is class-level so it
        # gates them both. Another env (different name) can still build
        # in parallel because each name has its own lock.
        lock = self._env_build_lock(env_name)
        already_held = not lock.acquire(blocking=False)
        if already_held:
            logger.info(
                f"Another build of {env_name} is in flight; waiting for "
                "it to finish before proceeding"
            )
            if progress_callback:
                progress_callback(
                    progress_text(
                        "environment.wait",
                        "Another rebuild of {name} is already running; waiting for it to finish...",
                        name=env_name,
                    ),
                    0.0,
                )
            lock.acquire(blocking=True)

        try:
            # The previous holder may have just finished a successful
            # build; pick up its result instead of starting our own.
            if env_path.exists() and self._validate_env(env_path):
                logger.info(
                    f"{env_name} was built while we were waiting; "
                    "skipping our own build"
                )
                return env_path

            yaml_path = self.get_env_yaml_path(manifest.env)

            # If env_path exists but is invalid (from failed previous
            # attempt), move it out of the way before retrying.
            if env_path.exists():
                logger.warning(
                    f"Replacing invalid/incomplete environment at {env_path}"
                )
                self.retire_env(env_path)

            logger.info(f"Creating environment {env_name} from {yaml_path}")
            self._create_env(env_name, env_path, yaml_path, progress_callback, job_id)

            return env_path
        finally:
            lock.release()

    def _parse_env_yaml(self, yaml_path: Path) -> tuple[int, int]:
        """
        Parse environment.yml to count conda and pip packages.

        Args:
            yaml_path: Path to environment.yml file

        Returns:
            Tuple of (conda_package_count, pip_package_count)
        """
        import yaml

        with open(yaml_path) as f:
            env_config = yaml.safe_load(f)

        conda_count = 0
        pip_count = 0

        # Count conda packages (top-level dependencies, excluding pip itself)
        dependencies = env_config.get("dependencies", [])
        for dep in dependencies:
            if isinstance(dep, str):
                # Skip 'pip' entry itself
                if not dep.startswith("pip"):
                    conda_count += 1
            elif isinstance(dep, dict) and "pip" in dep:
                # Count pip packages
                pip_packages = dep["pip"]
                for pkg in pip_packages:
                    # Skip comments and flags
                    if isinstance(pkg, str) and not pkg.strip().startswith("#"):
                        pip_count += 1

        return conda_count, pip_count

    def _create_env(
        self,
        env_name: str,
        env_path: Path,
        yaml_path: Path,
        progress_callback: Callable[[str, float], None] | None = None,
        job_id: str | None = None,
    ) -> None:
        """
        Create micromamba environment from YAML file.

        Args:
            env_name: Environment name
            env_path: Path where environment will be created
            yaml_path: Path to environment.yml file
            progress_callback: Optional callback function(message: str, progress: float)
            job_id: Optional cancellation key passed to stream_with_tail so
                the micromamba subprocess can be killed on cancel.

        Raises:
            RuntimeError: If environment creation fails
            JobCancelledError: If the build was cancelled via job_id
        """
        # Bound before the try because the cleanup handler below reads it.
        # It used to be assigned partway in, after `_ensure_runtime_dirs`
        # and the YAML parse, both of which can raise. A failure there sent
        # the handler looking for a name that did not exist yet, so the
        # user got an UnboundLocalError instead of the thing that actually
        # went wrong.
        temp_env_path = env_path.parent / f".{env_name}.tmp"
        try:
            # Heal any missing on-disk state (bin/, envs/, micromamba binary)
            # before invoking subprocess. Reset application + a stale cached
            # manager would otherwise crash with ENOENT inside Popen.
            self._ensure_runtime_dirs()

            # Parse YAML to count packages and allocate progress ranges
            conda_count, pip_count = self._parse_env_yaml(yaml_path)
            logger.info(
                f"Environment has {conda_count} conda packages and {pip_count} pip packages"
            )

            # Dynamically allocate progress based on package counts
            # Each package (conda or pip) is weighted equally
            total_packages = conda_count + pip_count

            if total_packages > 0:
                conda_progress_range = conda_count / total_packages
                pip_count / total_packages
            else:
                # Fallback if no packages (shouldn't happen)
                conda_progress_range = 0.5

            # Reserve 5% for initial setup, distribute rest between conda and pip
            conda_start = 0.05
            conda_end = 0.05 + (0.95 * conda_progress_range)
            pip_start = conda_end
            pip_end = 1.0

            logger.info(
                f"Progress allocation: conda {conda_start:.0%}-{conda_end:.0%}, "
                f"pip {pip_start:.0%}-{pip_end:.0%}"
            )
            # Create environment with micromamba
            if progress_callback:
                progress_callback(
                    progress_text("environment.start", "Starting package installation..."), 0.1
                )

            # (temp_env_path is bound above the try, so the cleanup
            # handler can always read it.)

            # Old copies that retire_env could not delete at the time
            # (antivirus still scanning). Best effort: one that is still
            # locked stays until a later build.
            for old in env_path.parent.glob(f".{env_path.name}.old-*"):
                if not safe_rmtree(old):
                    logger.warning(f"Could not remove old environment {old}")

            # Clean up any existing temp directory from previous failed attempts
            if not self._discard_temp_env(temp_env_path, "stale"):
                # On Windows a killed run can leave the temp dir locked
                # (open handle, antivirus scan). Building into a leftover
                # half-env is exactly what made a retry stall early, so
                # don't reuse it: fall back to a fresh unique temp path.
                temp_env_path = (
                    env_path.parent / f".{env_name}.tmp-{uuid.uuid4().hex[:8]}"
                )
                logger.warning(
                    f"Building into a fresh temp path instead: {temp_env_path}"
                )

            # micromamba materialises temp files next to the spec file
            # (pip requirement fragments), so the yaml's directory must be
            # writable. The bundled yaml lives inside the installed app
            # resources, which are read-only on Linux (AppImage FUSE mount,
            # root-owned /opt for a deb). Build from a copy in the writable
            # envs dir instead.
            yaml_copy_path = env_path.parent / f".{env_name}.environment.yml"
            # newline="" so the copy keeps the bundled file's line
            # endings instead of Windows text-mode translation.
            yaml_text = substitute_bundled_wheels(
                yaml_path.read_text(encoding="utf-8"), BUNDLED_WHEELS_DIR
            )
            yaml_text = substitute_pytorch_index(
                yaml_text, get_settings().pytorch_index_url
            )
            yaml_copy_path.write_text(
                yaml_text, encoding="utf-8", newline=""
            )

            logger.info(f"Running micromamba create for {env_name} (temp: {temp_env_path})...")
            cmd = [
                str(self.micromamba_path),
                "create",
                "-f",
                str(yaml_copy_path),
                "-p",
                str(temp_env_path),  # Create in temp location
                "-y",
                "-v",  # Verbose output for better progress tracking
                "--no-rc",  # Don't use .condarc
                # Skip byte-compiling .py to .pyc during the conda link step.
                # That step goes silent for minutes (worse on corporate
                # Windows where antivirus scans each of the thousands of new
                # files), which looked like a hang to a beta tester. Python
                # compiles each module on first import instead: a tiny,
                # one-time cost, not worth a multi-minute stall at install.
                "--no-pyc",
                # Fail after waiting 5 min for a package lock instead of
                # hanging forever on a stale lock left by a killed run.
                "--lock-timeout",
                "300",
            ]

            # Subprocess env tuning. Verbose pip is needed for the line
            # parser below to surface progress. The retry / timeout knobs
            # mirror the legacy AddaxAI Windows workflow: a single dropped
            # TCP packet during the 2.3 GB torch download otherwise nukes
            # the whole install and the user has to start over.
            # clean_python_env keeps the user's personal site-packages and
            # PYTHONPATH out of the build (pip runs inside the new env).
            env = clean_python_env()
            env["PIP_VERBOSE"] = "1"
            env["PIP_DEFAULT_TIMEOUT"] = "120"
            env["PIP_RETRIES"] = "5"
            # pip draws no progress bar at all when its output is a pipe,
            # so the 3.4 GB torch wheel used to arrive in silence: the
            # caption froze for an hour and users restarted setup,
            # discarding the partial download (beta report 2026-08-15).
            # `raw` is the machine-readable bar, one throttled
            # "Progress <done> of <total>" line per few MB. Added in pip
            # 22.1; our oldest env resolves pip 24.3.
            env["PIP_PROGRESS_BAR"] = "raw"
            env["MAMBA_REMOTE_CONNECT_TIMEOUT_SECS"] = "120"
            env["MAMBA_REMOTE_READ_TIMEOUT_SECS"] = "120"
            env["MAMBA_REMOTE_MAX_RETRIES"] = "5"
            # Without a root prefix micromamba caches packages and the
            # package index in %APPDATA%\mamba or ~/.mamba, outside
            # anything a reinstall or Reset removes, and shared with any
            # other conda install the user has. A malformed cached shard
            # index crashes micromamba 2.9.0 on every run (memory fault,
            # no output), and a bad cache there would survive anything a
            # user tries. Overrides a root prefix the user set for
            # something else.
            env["MAMBA_ROOT_PREFIX"] = str(self.mamba_root_prefix)
            # Windows schannel refuses a certificate whose revocation it
            # cannot check, and a network that inspects TLS re-signs with
            # certificates carrying no CRL or OCSP pointer, so every
            # environment build dies before the first package is read.
            # This is the user's explicit opt-out, written from the setup
            # screen. Read here on every build rather than passed in, so
            # all four build sites honour it, including the headless
            # --setup CLI. Only the revocation lookup is skipped; the
            # certificate chain, host name and expiry are still verified.
            # The value must be "true": micromamba parses it as YAML and
            # "1" dies with a bad-conversion backtrace (mamba issue #2751,
            # still present in the 2.8.1 we ship).
            if revocation_skip_allowed():
                env["MAMBA_SSL_NO_REVOKE"] = "true"
                logger.warning(
                    f"Building {env_name} without certificate revocation "
                    f"checks ({revocation_marker_path()} is present)"
                )
            # Take an older prebuilt wheel over a newer source package.
            # A source package means compiling on the user's machine,
            # which needs a C++ compiler a typical Windows user does not
            # have. stringzilla 5.1.2 shipped without a cp311 win_amd64
            # wheel on 2026-08-12 and blocked every fresh Windows install
            # until it was pinned by hand; two users reported it inside
            # 36 hours, and nothing would have told us otherwise.
            # This can only move packages we never pinned: everything we
            # depend on deliberately carries an exact == in the YAMLs.
            # Set here rather than as `- --prefer-binary` in each pip
            # section, because one env var covers all five envs on all
            # three platforms and cannot drift between the 15 files.
            env["PIP_PREFER_BINARY"] = "1"

            # pip stages downloads and build dirs in TMPDIR. On Ubuntu
            # 24.10+ /tmp is a tmpfs capped at half the RAM with per-user
            # quotas, and the multi-GB torch download dies there with
            # EDQUOT (Linux beta report 2026-07-05). Point pip at a
            # disk-backed dir we own instead. POSIX only: Windows uses
            # TEMP/TMP and has no tmpfs problem, so leave it untouched.
            pip_tmp_dir = env_path.parent / f".{env_name}.pip-tmp"
            if os.name == "posix":
                pip_tmp_dir.mkdir(parents=True, exist_ok=True)
                env["TMPDIR"] = str(pip_tmp_dir)

            # Seed at the floor we just announced via the explicit
            # "Starting package installation..." callback above. The
            # first uncategorised micromamba line would otherwise emit
            # 0.0 and the bar would slide back to zero for the entire
            # ~30 s resolve phase.
            current_progress = ENV_PROGRESS_FLOOR

            def on_micromamba_line(line: str) -> None:
                nonlocal current_progress
                new_progress, caption = parse_micromamba_progress(
                    line,
                    current_progress,
                    conda_start=conda_start,
                    conda_end=conda_end,
                    pip_start=pip_start,
                    pip_end=pip_end,
                )
                current_progress = new_progress
                if progress_callback:
                    progress_callback(caption, current_progress)
                logger.debug(f"micromamba: {line}")

            try:
                # Keep more than the default 300 lines. The failure we
                # translate into an actionable error is a schannel line
                # that micromamba prints while fetching the package
                # index, and anything printed after it pushes it out of
                # the window. Costs a few kilobytes of memory.
                result = stream_with_tail(
                    cmd,
                    env=env,
                    on_line=on_micromamba_line,
                    job_id=job_id,
                    max_tail=1000,
                )
            finally:
                yaml_copy_path.unlink(missing_ok=True)
                shutil.rmtree(pip_tmp_dir, ignore_errors=True)

            # A cancel kills micromamba mid-run, which surfaces here as a
            # non-zero exit. Distinguish that from a genuine build failure
            # so the user sees "cancelled", not a scary error. Clean the
            # half-built temp env either way.
            if job_id is not None and is_cancel_requested(job_id):
                self._discard_temp_env(temp_env_path, "cancelled")
                logger.info(f"Environment build for {env_name} cancelled")
                raise JobCancelledError()

            if result.returncode != 0:
                # Surface the captured tail at ERROR so backend.log holds
                # the pip stack-trace, not just the libmamba summary line.
                # This comes before the cleanup on purpose: the cleanup can
                # fail, and the log must hold the build error regardless.
                log_subprocess_failure("micromamba create", cmd, result)
                self._discard_temp_env(temp_env_path, "failed")
                # Windows could not check whether the download server's
                # certificate was revoked. Scan the whole captured output,
                # not the five lines shown below: the schannel line sits
                # above the summary and gets trimmed out of the tail.
                #
                # Only raised while the opt-out is absent. If it is already
                # set and this still happens, skipping the check was not
                # the cure, so the user gets the ordinary error instead of
                # a button that would change nothing.
                if is_revocation_failure(result.output_tail) and not revocation_skip_allowed():
                    raise TlsRevocationCheckError(
                        "Windows could not check whether the security "
                        "certificate of the download server has been "
                        "revoked, so the analysis environment could not "
                        "be downloaded. This is common on a company "
                        "network that inspects secure traffic."
                    )
                # yaml-cpp could not open the spec file. On Windows that
                # is the data folder path holding a non-ASCII character
                # (see NonAsciiPathError). The fix is moving the folder,
                # so say that instead of showing the YAML error.
                if platform.system() == "Windows" and is_non_ascii_path_failure(
                    result.output_tail, yaml_copy_path
                ):
                    chars = ", ".join(
                        sorted({c for c in str(yaml_copy_path) if not c.isascii()})
                    )
                    raise NonAsciiPathError(
                        f"The analysis environment cannot be built in "
                        f"{self.envs_dir.parent}. The folder name contains a "
                        f"character outside the basic Latin alphabet ({chars}), "
                        f"and the tool that builds the environment cannot open "
                        f"files on such a path on Windows. Point AddaxAI at a "
                        f"folder without such characters by setting "
                        f"ADDAXAI_USER_DATA_DIR, for example to "
                        f"C:\\AddaxAI-data, then start AddaxAI again."
                    )
                # micromamba's final line on any pip failure is the
                # constant "critical libmamba pip failed to install
                # packages", which names no cause. The real error sits a
                # few lines above it, in pip's own output, so show those
                # instead. The full command is already in backend.log via
                # log_subprocess_failure, so it is left out here: it
                # pushed the useful lines off the screen.
                #
                # Five lines, not more. pip's closing summary block names
                # the failing package twice and fits in five; at eight it
                # also dragged in the previous package's wheel hash and
                # cache path, which read as the cause, and it pushed the
                # Try again button below the fold at the app's minimum
                # window size (1024x768).
                #
                # A run that produced no output at all still has to say
                # something, and last_line cannot fill that gap: it is
                # only ever set together with output_tail, so an empty
                # tail always means an empty last_line.
                tail = "\n".join(result.output_tail[-5:]) or "(no output)"
                raise RuntimeError(
                    f"micromamba create failed (exit {result.returncode}):\n{tail}"
                )

            if progress_callback:
                progress_callback(
                    progress_text("environment.installed", "Packages installed successfully"), 0.95
                )

            logger.info(f"Environment created in temporary location: {temp_env_path}")

            # Atomic rename - only move to final location if creation was successful
            if progress_callback:
                progress_callback(
                    progress_text("environment.finalize", "Finalizing environment..."), 0.98
                )

            logger.info(f"Moving environment from {temp_env_path} to {env_path}")
            _rename_with_retries(temp_env_path, env_path)

            logger.info(f"Environment {env_name} created successfully at {env_path}")

            # Record which bundled YAML this env was built from so a
            # later drift check can spot when the YAML moves on. Best
            # effort: a write failure here doesn't break the install,
            # it just means drift detection won't fire for this env
            # until the next successful create.
            try:
                sentinel = env_path / ENV_YAML_SHA_FILENAME
                sentinel.write_text(hash_yaml_file(yaml_path))
                logger.info(
                    f"Wrote YAML hash sentinel to {sentinel}"
                )
            except Exception as e:
                logger.warning(
                    f"Failed to write YAML hash sentinel for {env_name}: {e}"
                )

            if progress_callback:
                progress_callback(progress_text("environment.ready", "Environment ready"), 1.0)

        except JobCancelledError:
            # Cancelled mid-build. The temp env was already removed at the
            # cancel checkpoint above; propagate cleanly so the worker
            # reports cancellation rather than a build failure.
            raise
        except (TlsRevocationCheckError, NonAsciiPathError):
            # Same reason as the cancel above: the failure branch already
            # removed the temp env, and the message is written for the
            # user. Re-wrapping it would bury both the wording and the
            # type the API needs to tag the failure for the wizard.
            raise
        except Exception as e:
            # Clean up failed environment - only if rename hasn't happened yet
            # If temp still exists, remove it. If rename happened, remove final location.
            if temp_env_path.exists():
                self._discard_temp_env(temp_env_path, "failed")
            elif env_path.exists():
                # Rename happened but something failed after
                logger.warning(f"Cleaning up failed environment at {env_path}")
                try:
                    self._safe_rmtree(env_path)
                except Exception as cleanup_error:
                    logger.warning(f"Failed to clean up environment: {cleanup_error}")
            raise RuntimeError(f"Failed to create environment {env_name}: {e}") from e

    def _validate_env(self, env_path: Path) -> bool:
        """
        Validate that an environment exists, has its Python binary on
        disk, AND that interpreter actually boots. The boot probe
        catches envs whose `python.exe` file survived but whose stdlib
        was pruned: Windows Defender quarantining `Lib/encodings/`,
        antivirus / Storage Sense cleanup, partial copy, interrupted
        rename, etc. Without this probe, the env reports "valid" right
        up until a worker subprocess crashes with
        `ModuleNotFoundError: No module named 'encodings'` and the user
        sees only "Classification worker exited with code 1".

        The probe imports the stdlib C extension modules (the `.pyd`
        files in `DLLs\\` on Windows) rather than only `sys`, because
        antivirus quarantines those individually while interpreter boot
        stays intact. Seen in the field 2026-08: an env whose
        `select.pyd` and `unicodedata.pyd` were gone passed the old
        probe and then failed every analysis on tqdm's
        `from unicodedata import ...`.

        Returns False when the env is provably broken: missing binary,
        or the probe failed twice in a row (it cannot launch, or it ran
        and exited non-zero). A timeout returns True: a genuinely broken
        env fails in milliseconds, while antivirus scanning makes
        python.exe on a healthy env take 10+ seconds to start (observed
        repeatedly on the same field machine). Treating slow as broken
        is what lets `get_or_create_env` wipe and rebuild a healthy
        multi-GB env.

        One failure is not proof either, for the same reason. A healthy
        env's probe died with an access violation five times in ten
        weeks on one machine and passed seconds later each time (field
        report 2026-11-23). A broken env fails both tries.
        """
        if self._megadetector_differs_from_recipe(env_path):
            return False
        return self.env_boots(env_path)

    def env_boots(self, env_path: Path) -> bool:
        """The boot half of `_validate_env`: the env's Python is there and
        starts, whatever package versions it holds. The setup check asks
        only this, so an env that is merely outdated never locks the app
        at launch; the model set-up asks `_validate_env` and rebuilds it."""
        python_path = self._get_python_path(env_path)
        if not python_path.exists():
            return False

        failure = self._boot_probe_failure(python_path)
        if failure is None:
            return True
        logger.warning(f"Boot probe at {env_path} {failure}; trying once more")
        time.sleep(_BOOT_PROBE_RETRY_PAUSE_SECONDS)
        failure = self._boot_probe_failure(python_path)
        if failure is None:
            logger.info(f"Boot probe at {env_path} passed on the second try")
            return True
        logger.warning(f"Boot probe at {env_path} {failure}; the env reads as broken")
        return False

    def _megadetector_differs_from_recipe(self, env_path: Path) -> bool:
        """True when the env's recipe pins megadetector and the env holds
        another version.

        The photo detection script calls parts of the package that change
        between versions (see `detection_script.py`), so it supports the
        pinned version only. An env on another version reads as not
        usable for a model, so the model set-up (the "Set up" dialog of a
        project or a folder run) rebuilds it before an analysis. A rebuild
        is otherwise only offered in a notice that can be closed. The app
        itself still starts on such an env (`env_boots`). Read from the
        package's `dist-info` folder, so nothing is started.
        """
        env_name = env_path.name.removeprefix("env-")
        try:
            recipe = self.get_env_yaml_path(env_name).read_text()
        except (OSError, RuntimeError):
            return False
        pin = re.search(r"^\s*-\s*megadetector==([\w.]+)\s*$", recipe, re.MULTILINE)
        if pin is None:
            return False
        installed = {
            path.name.removeprefix("megadetector-").removesuffix(".dist-info")
            for pattern in (
                "lib/python3*/site-packages/megadetector-*.dist-info",
                "Lib/site-packages/megadetector-*.dist-info",
            )
            for path in env_path.glob(pattern)
        }
        if pin.group(1) in installed:
            return False
        logger.warning(
            f"{env_path.name} has megadetector {sorted(installed) or 'missing'}, "
            f"its recipe pins {pin.group(1)}; the env reads as not usable"
        )
        return True

    def _boot_probe_failure(self, python_path: Path) -> str | None:
        """
        Run the boot probe once. Returns None when it passed or timed
        out, else what went wrong, worded to follow "Boot probe at X".

        Runs under `clean_python_env()` like every other env python, so
        the probe sees what the workers see and a native crash leaves
        its stack in stderr instead of only an exit code.
        """
        try:
            result = subprocess.run(
                [str(python_path), "-c", _BOOT_PROBE_SCRIPT],
                capture_output=True,
                timeout=10,
                env=clean_python_env(),
            )
        except subprocess.TimeoutExpired:
            logger.warning(
                f"Boot probe timed out for {python_path}; "
                f"treating as valid (slow machine, not a broken env)"
            )
            return None
        except OSError as e:
            return f"could not start: {e}"

        if result.returncode != 0:
            stderr_tail = (result.stderr or b"").decode(errors="replace")[-500:]
            return f"exited with {result.returncode}; stderr tail: {stderr_tail}"
        return None

    def check_yaml_drift(self, env_name: str) -> bool | None:
        """
        Check whether an installed environment's YAML hash sentinel
        still matches the current bundled YAML.

        Returns:
            True  if the sentinel is present and disagrees with the
                  current bundled YAML hash (drift; rebuild needed).
            False if the sentinel is present and agrees (in sync).
            None  if the env or sentinel is absent (legacy install
                  predating drift detection, or env not built yet).
                  Caller should treat as "unknown but valid" and skip.

        Never raises: filesystem errors, missing YAML files, and
        unsupported platforms all collapse into None so a drift check
        can't take down startup.
        """
        env_path = self.envs_dir / f"env-{env_name}"
        if not env_path.exists():
            return None

        sentinel = env_path / ENV_YAML_SHA_FILENAME
        if not sentinel.exists():
            return None

        try:
            stored = sentinel.read_text().strip()
            yaml_path = self.get_env_yaml_path(env_name)
            current = hash_yaml_file(yaml_path)
        except (OSError, FileNotFoundError, RuntimeError) as e:
            logger.warning(
                f"Could not check YAML drift for env {env_name}: {e}"
            )
            return None

        return stored != current

    def retire_env(self, env_path: Path) -> None:
        """
        Move an installed environment out of the way, then delete it.

        The one way an environment is replaced. Deleting in place stops
        at the first locked file and leaves a half-deleted env whose
        python still boots, so every check passes while files the app
        needs are gone. That is what a Windows beta tester got from
        "Update now" (2026-11-03): the delete stopped at a locked
        `DLLs\\select.pyd` after `bin\\` with exiftool was already gone.

        A rename is all or nothing. If it is refused, the RuntimeError
        reaches the user and the environment is untouched. A copy that
        cannot be deleted afterwards is harmless: `_create_env` sweeps
        `.{name}.old-*` before every build.

        This deletes a folder, so anything that is not directly in the
        envs folder is refused.
        """
        if env_path.parent != self.envs_dir:
            raise ValueError(f"Refusing to delete a folder outside {self.envs_dir}: {env_path}")
        old = env_path.parent / f".{env_path.name}.old-{uuid.uuid4().hex[:8]}"
        logger.info(f"Moving environment {env_path} aside to {old}")
        _rename_with_retries(env_path, old, what="move the old environment aside")
        if not safe_rmtree(old):
            logger.warning(
                f"Old environment left at {old}; it is removed at the next "
                "environment build"
            )

    def _discard_temp_env(self, path: Path, why: str) -> bool:
        """
        Best-effort removal of a half-built temporary environment.

        Returns True when the path is gone afterwards (or never existed).

        Deliberately swallows, unlike `_safe_rmtree`, because a temp env
        is removed on the way to reporting something else: a failed build,
        a cancel, or a stale folder before a fresh build. On Windows the
        antivirus is often still scanning the files micromamba just wrote,
        and the delete then fails with WinError 5 on one `.pyd`. Letting
        that escape replaced the build error on the setup screen with the
        cleanup error, which names a file and not a cause (beta report,
        McAfee, 2026-09-10). A folder that survives is harmless: the next
        build cannot remove it either and moves to a fresh temp path.
        """
        if not path.exists():
            return True
        logger.warning(f"Removing {why} temporary environment at {path}")
        try:
            self._safe_rmtree(path)
        except Exception as e:
            logger.warning(f"Could not remove temporary environment {path}: {e}")
            return False
        return not path.exists()

    def _safe_rmtree(self, path: Path) -> None:
        """
        Safely remove a directory tree, handling permission errors on macOS.

        Args:
            path: Path to directory to remove
        """
        import stat

        def handle_remove_readonly(func, path, exc):
            """Handle permission errors by making files writable."""
            if not os.access(path, os.W_OK):
                # Change permissions and retry
                os.chmod(path, stat.S_IWUSR | stat.S_IRUSR | stat.S_IXUSR)
                func(path)
            else:
                raise

        shutil.rmtree(path, onerror=handle_remove_readonly)

    def get_python(self, env_name: str) -> Path:
        """
        Get path to Python executable in environment.

        Args:
            env_name: Environment name (with env- prefix, e.g., "env-megadetector")

        Returns:
            Path to python executable

        Raises:
            FileNotFoundError: If environment doesn't exist
        """
        env_path = self.envs_dir / env_name
        if not env_path.exists():
            raise FileNotFoundError(f"Environment not found: {env_name}")

        python_path = self._get_python_path(env_path)
        if not python_path.exists():
            raise FileNotFoundError(f"Python not found in environment {env_name}: {python_path}")

        return python_path

    def _get_python_path(self, env_path: Path) -> Path:
        """Get Python executable path for platform."""
        if platform.system() == "Windows":
            return env_path / "python.exe"
        return env_path / "bin" / "python"
