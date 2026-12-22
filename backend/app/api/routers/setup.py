"""
First-run setup endpoints.

The desktop app is gated by a one-time setup wizard on first launch.
Setup has two parts: install env-addaxai-base via micromamba, and
download the default model weights (MDv5A + DINOv2-S) from HuggingFace.
Both run in a background thread driven by POST /api/setup/install-env;
the wizard polls /api/setup/status at ~1.5s and watches progress.

Polling rather than WebSocket: this is a one-shot UI staring at a
single progress bar for 10-30 minutes, polling at 1.5s costs nothing
and keeps the implementation small.

Module-level state intentionally resets when the server restarts: a
restart while installing is treated as "no install in progress", and
the user clicks Install again. Both the env manager and the HF
downloader are idempotent and resume safely.
"""

import asyncio
import shutil
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, field_validator

from app.core.config import get_settings
from app.core.logging_config import get_logger
from app.core.progress_text import progress_text, step_of, step_text
from app.ml.agpl_acceptance import AGPL_MARKER_FILENAME
from app.ml.environment_manager import (
    EnvironmentManager,
    NonAsciiPathError,
    TlsRevocationCheckError,
    allow_revocation_skip,
    shipped_env_names,
)
from app.ml.hf_downloader import NetworkBlockedError
from app.ml.model_storage import ModelStorage
from app.ml.schemas.model_manifest import ModelManifest
from app.services import legacy_install
from app.utils.exiftool_bin import bundled_exiftool_path
from app.utils.ffmpeg_bin import APP_ENV, bundled_ffmpeg_path
from app.utils.fs_remove import safe_rmtree
from app.utils.windows_security import smart_app_control_state

logger = get_logger(__name__)
router = APIRouter(prefix="/api/setup", tags=["Setup"])

# What footage the user said they work on, at first-run setup. The two
# values are the catalog's `ModelManifest.domain` values, spelled out
# here rather than imported from it for the same reason the default
# models below are inline: setup has to work with no catalog.
DataType = Literal["camera_trap", "underwater"]
DEFAULT_DATA_TYPE: DataType = "camera_trap"

_REQUIRED_ENV = APP_ENV

# The embedder is domain-free (it embeds any crop) and runs in the base
# env, so both data types install it.
_EMBEDDER: dict = {
    "type_dir": "emb",
    "category": "embedding",
    "model_id": "DINOV2-VITS14",
    "friendly_name": "DINOv2 ViT-S/14",
    "emoji": "🧠",
    "model_fname": "dinov2_vits14_pretrain.pth",
    "hf_repo": "Addax-Data-Science/DINOV2-VITS14",
    "env": _REQUIRED_ENV,
}

# Default models the wizard installs from HuggingFace, per data type.
# Held inline rather than read from the catalog so first-run setup works
# even if the catalog updater is still running or unreachable. The HF
# repos sit under the Addax-Data-Science org (same convention
# ModelStorage falls back to). One detector each: the general-purpose
# model of that domain, the same default the setup forms start on.
_DEFAULT_MODELS: dict[DataType, tuple[dict, ...]] = {
    "camera_trap": (
        {
            "type_dir": "det",
            "category": "detection",
            "model_id": "MD5A-0-0",
            "friendly_name": "MegaDetector v5A",
            "emoji": "🦌",
            "model_fname": "md_v5a.0.0.pt",
            "hf_repo": "Addax-Data-Science/MD5A-0-0",
            "env": _REQUIRED_ENV,
        },
        _EMBEDDER,
    ),
    "underwater": (
        {
            "type_dir": "det",
            "category": "detection",
            "model_id": "CFD-NANO-1-0",
            "friendly_name": "Community Fish Detector nano",
            "emoji": "🐟",
            "model_fname": (
                "cfd-rf-detr-nano-640-2026.02.02.cp-011.20260706-release.pth"
            ),
            "hf_repo": "Addax-Data-Science/CFD-NANO-1-0",
            "env": "marine",
        },
        _EMBEDDER,
    ),
}


class _InstallState:
    """In-memory state for the env-install background task."""

    def __init__(self) -> None:
        self.in_progress: bool = False
        self.progress_pct: float = 0.0
        self.message: str = ""
        self.error: str | None = None
        # Machine-readable cause, set only for failures the UI can offer a
        # specific remedy for. None for every ordinary failure.
        self.error_kind: str | None = None
        self._lock = threading.Lock()

    def start(self) -> bool:
        """Return True if started, False if already running."""
        with self._lock:
            if self.in_progress:
                return False
            self.in_progress = True
            self.progress_pct = 0.0
            self.message = progress_text("setup.start", "Starting install...")
            self.error = None
            self.error_kind = None
            return True

    def update(self, message: str, progress: float) -> None:
        with self._lock:
            self.message = message
            self.progress_pct = max(0.0, min(1.0, progress)) * 100.0

    def finish(
        self, error: str | None = None, error_kind: str | None = None
    ) -> None:
        with self._lock:
            self.in_progress = False
            self.progress_pct = 100.0 if error is None else self.progress_pct
            self.error = error
            self.error_kind = error_kind
            if error is None:
                self.message = progress_text("setup.done", "Install complete")


_install_state = _InstallState()
_env_manager: EnvironmentManager | None = None


def _get_env_manager() -> EnvironmentManager:
    global _env_manager
    if _env_manager is None:
        _env_manager = EnvironmentManager()
    return _env_manager


def _models_present(models_dir: Path, data_type: DataType = DEFAULT_DATA_TYPE) -> bool:
    for spec in _DEFAULT_MODELS[data_type]:
        weight = models_dir / spec["type_dir"] / spec["model_id"] / spec["model_fname"]
        if not weight.is_file():
            return False
    return True


def _required_envs(data_type: DataType = DEFAULT_DATA_TYPE) -> tuple[str, ...]:
    """
    Every environment this data type's setup needs, base env first.

    The base env is in every list whatever the user picked: the app's
    ffmpeg lives in it (`utils/ffmpeg_bin.APP_ENV`), so it is what
    decodes any video frame a user looks at, and the default embedder
    runs in it too. Underwater adds `env-marine`, the env of the default
    underwater detector (the Community Fish Detector). SharkTrack runs in
    `env-ultralytics`, built only once the user accepts its licence.
    """
    envs = [_REQUIRED_ENV]
    for spec in _DEFAULT_MODELS[data_type]:
        if spec["env"] not in envs:
            envs.append(spec["env"])
    return tuple(envs)


def _env_path(env_name: str = _REQUIRED_ENV) -> Path:
    return _get_env_manager().envs_dir / f"env-{env_name}"


def _env_present(env_name: str = _REQUIRED_ENV) -> bool:
    env_path = _env_path(env_name)
    if not env_path.exists():
        return False
    # Reuse env_manager's own boot check so a half-installed env counts
    # as missing and the wizard re-runs cleanly. Not `_validate_env`: an
    # env that boots but holds an outdated package is rebuilt by the
    # model set-up, and must not lock the whole app at launch.
    if not _get_env_manager().env_boots(env_path):
        return False
    # The base env is also checked for its two binaries, which the boot
    # probe cannot see. exiftool, which only it ships: without it no
    # folder can be scanned, and a base env that lost its bin/ to a broken
    # delete still boots fine (Windows beta report, 2026-11-04). ffmpeg:
    # without it no video can be analysed, and a base env from before
    # 7.20.0 has none. Rebuilding such an env is otherwise only offered,
    # in a notice that can be closed, so this is what makes the update
    # happen: setup reads the env as missing and replaces it. Only the
    # base env is asked, because no other env predates its own ffmpeg.
    if env_name != _REQUIRED_ENV:
        return True
    return (
        bundled_exiftool_path(env_path).is_file()
        and bundled_ffmpeg_path(env_path).is_file()
    )


def outdated_envs(data_type: DataType = DEFAULT_DATA_TYPE) -> tuple[str, ...]:
    """The required envs that start but that no model may run in
    (`EnvironmentManager._validate_env`): an env holding another
    megadetector than its recipe pins. Passed to `run_setup` as
    `force_envs`, they are rebuilt like any env the user updates."""
    em = _get_env_manager()
    return tuple(
        name
        for name in _required_envs(data_type)
        if _env_present(name) and not em._validate_env(_env_path(name))
    )


def _envs_present(data_type: DataType = DEFAULT_DATA_TYPE) -> bool:
    return all(_env_present(name) for name in _required_envs(data_type))


class SetupStatus(BaseModel):
    """Status surfaced to the wizard. Polled at ~1.5s."""

    ready: bool
    models_installed: bool
    env_installed: bool
    install_in_progress: bool
    progress_pct: float
    message: str
    # Which progress line `message` is, so the front end can write it in the
    # user's language. None for a raw line of the installer.
    step: dict[str, Any] | None
    error: str | None
    # "tls_revocation" when the build died because Windows could not check
    # certificate revocation and the user has not accepted skipping it.
    # The wizard uses this to offer that choice. "network_blocked" when a
    # model download was answered with a web filter's block page; the
    # wizard links the matching help section. None otherwise.
    error_kind: str | None
    user_data_dir: str


@router.get("/status", response_model=SetupStatus)
def get_setup_status(data_type: DataType = DEFAULT_DATA_TYPE) -> SetupStatus:
    """
    Readiness for one data type: its default models and the envs they
    need. The caller passes what the user picked at setup (the frontend
    keeps that choice), so a marine install is not reported unready for
    missing MegaDetector, and a camera trap install is not held up by an
    env it will never use.
    """
    settings = get_settings()
    models_dir = settings.models_dir

    models_ok = _models_present(models_dir, data_type)
    # Never probe the envs while an install runs. The probe starts the
    # env's own python.exe, which keeps its DLLs open; a rebuild wiping
    # that env at the same moment is refused on Windows. The rebuild
    # modal polls this every 1.5 s, and its first poll lands within
    # milliseconds of the wipe (beta report, 2026-11-04). "Not ready" is
    # also simply true while it is being built.
    env_ok = False if _install_state.in_progress else _envs_present(data_type)

    return SetupStatus(
        ready=models_ok and env_ok,
        models_installed=models_ok,
        env_installed=env_ok,
        install_in_progress=_install_state.in_progress,
        progress_pct=_install_state.progress_pct,
        message=_install_state.message,
        step=step_of(_install_state.message),
        error=_install_state.error,
        error_kind=_install_state.error_kind,
        user_data_dir=str(settings.user_data_dir),
    )


def _build_env_manifest(env_name: str = _REQUIRED_ENV) -> ModelManifest:
    """
    Build the minimal ModelManifest the env_manager needs to resolve the
    env yaml. Only `.env` is actually read by the install path; everything
    else is required by the schema but ignored at this site.

    Parameterised on env_name so the rebuild flow can drive a fresh
    install of any shipped env (`pytorch`, `tensorflow-v1`, etc.), not
    just the default one the wizard installs at first launch.
    """
    return ModelManifest(
        model_id=f"setup-stub-{env_name}",
        friendly_name=f"{env_name} environment",
        emoji="⚙️",
        env=env_name,
        model_fname="setup-stub",
        description="Synthetic manifest used by the first-run setup wizard.",
        developer="AddaxAI",
        info_url="https://github.com/PetervanLunteren/AddaxAI",
        min_app_version="0.1.0",
    )


def _build_default_model_manifest(spec: dict) -> ModelManifest:
    """
    Build a synthetic ModelManifest pointing at the HF repo for one of
    the default models. ModelStorage uses model_category for the
    on-disk path layout and hf_repo for the source.
    """
    m = ModelManifest(
        model_id=spec["model_id"],
        friendly_name=spec["friendly_name"],
        emoji=spec["emoji"],
        env=spec["env"],
        model_fname=spec["model_fname"],
        hf_repo=spec["hf_repo"],
        description=f"Default {spec['category']} model installed by the setup wizard.",
        developer="AddaxAI",
        info_url="https://github.com/PetervanLunteren/AddaxAI",
        min_app_version="0.1.0",
    )
    m.model_category = spec["category"]
    return m


def setup_complete(data_type: DataType = DEFAULT_DATA_TYPE) -> bool:
    """True when this data type's envs and default model weights are present."""
    settings = get_settings()
    return _envs_present(data_type) and _models_present(settings.models_dir, data_type)


def run_setup(
    progress_cb: Callable[[str, float], None],
    force_envs: tuple[str, ...] = (),
    data_type: DataType = DEFAULT_DATA_TYPE,
) -> None:
    """
    Run setup synchronously: the envs this data type needs plus HF
    downloads of its default model weights. All steps are idempotent so retrying after a
    partial failure picks up where it left off. Raises on failure.

    Progress is reported as progress_cb(message, fraction 0..1). Shared
    by the wizard endpoint (via _install_env_blocking) and the --setup
    CLI (app/setup_cli.py).

    `force_envs` lets the drift-rebuild flow request that specific
    envs be replaced and rebuilt regardless of whether they already
    exist on disk. Caller passes env names like "addaxai-base" or
    "pytorch". A required env that fails `_env_present()` is always
    replaced, never reused.
    """
    settings = get_settings()
    models_dir = settings.models_dir
    storage = ModelStorage(models_dir)
    em = _get_env_manager()

    # Move aside the envs requested for rebuild, plus every required env
    # that fails the presence check, before that check decides whether
    # to add an install step. The second case matters because
    # get_or_create_env only judges whether python boots, and would
    # reuse a base env without its exiftool or ffmpeg. retire_env raises when it
    # cannot move an env, which ends the install with that message and
    # leaves the env as it was.
    for env_name in force_envs:
        retire_path = em.envs_dir / f"env-{env_name}"
        if retire_path.exists():
            logger.info(f"Force-rebuild: replacing env at {retire_path}")
            em.retire_env(retire_path)
    for env_name in _required_envs(data_type):
        env_path = _env_path(env_name)
        if env_path.exists() and not _env_present(env_name):
            logger.info(f"Replacing incomplete env at {env_path}")
            em.retire_env(env_path)

    # Each step: (label_for_logs, fn(progress_cb)). Skipped if already
    # complete so retries go straight to whatever's missing.
    steps: list[tuple[str, Callable[[Callable[[str, float], None]], None]]] = []

    queued_envs: list[str] = []
    for env_name in _required_envs(data_type):
        if _env_present(env_name):
            continue
        queued_envs.append(env_name)
        label = (
            "Analysis environment"
            if env_name == _REQUIRED_ENV
            else f"Environment ({env_name})"
        )

        def _env_step(
            cb: Callable[[str, float], None], _name: str = env_name
        ) -> None:
            _get_env_manager().get_or_create_env(_build_env_manifest(_name), cb)

        steps.append((label, _env_step))

    # Add explicit rebuild steps for any forced env not already queued
    # above (a missing one is covered by the loop above, which installs
    # it rather than rebuilding it). Order doesn't matter for
    # correctness; users see them sequentially in the progress modal.
    for env_name in force_envs:
        if env_name in queued_envs:
            continue
        def _force_env_step(
            cb: Callable[[str, float], None],
            _name: str = env_name,
        ) -> None:
            _get_env_manager().get_or_create_env(
                _build_env_manifest(_name), cb
            )
        steps.append((f"Environment ({env_name})", _force_env_step))

    for spec in _DEFAULT_MODELS[data_type]:
        weight = (
            models_dir / spec["type_dir"] / spec["model_id"] / spec["model_fname"]
        )
        if weight.is_file():
            continue
        manifest = _build_default_model_manifest(spec)

        def _model_step(
            cb: Callable[[str, float], None], _m: ModelManifest = manifest
        ) -> None:
            storage.download_weights(_m, cb)

        steps.append((spec["friendly_name"], _model_step))

    if not steps:
        return

    # Equal-slot progress allocation. Env install dominates real time
    # but the bar stays alive either way; weighting it would just
    # surprise users when the downloads "sprint" through 80-100%.
    # Prefix messages with Step N/M when there is more than one step
    # so the user knows which phase is running. Mirrors the format
    # used by the in-app model install (routers/ml_models.py).
    n = len(steps)
    for i, (label, run) in enumerate(steps):
        slot_start = i / n
        slot_span = 1.0 / n
        logger.info(f"Setup step {i + 1}/{n}: {label}")

        def cb(
            msg: str,
            prog: float,
            _s: float = slot_start,
            _sp: float = slot_span,
            _i: int = i + 1,
        ) -> None:
            progress_cb(step_text(msg, _i, n) if n > 1 else msg, _s + prog * _sp)

        run(cb)


def _install_env_blocking(
    force_envs: tuple[str, ...] = (),
    data_type: DataType = DEFAULT_DATA_TYPE,
) -> None:
    """
    Wizard wrapper around run_setup. Runs in a thread and mirrors
    progress and the outcome into _install_state for the polling UI.
    """
    try:
        run_setup(_install_state.update, force_envs, data_type)
        _install_state.finish(error=None)
    except TlsRevocationCheckError as e:
        # Carries wording written for the user plus a remedy the wizard
        # can offer, so it is tagged rather than reported as a generic
        # failure.
        logger.error(f"Setup install failed: {e}", exc_info=True)
        _install_state.finish(error=str(e), error_kind="tls_revocation")
    except NonAsciiPathError as e:
        # The message names the character and the variable to set; the
        # wizard links to the page that says how to set one.
        logger.error(f"Setup install failed: {e}", exc_info=True)
        _install_state.finish(error=str(e), error_kind="non_ascii_path")
    except NetworkBlockedError as e:
        # Same idea: the message names the blocked host and the wizard
        # points at the help section for it, instead of inviting retries.
        logger.error(f"Setup install failed: {e}", exc_info=True)
        _install_state.finish(error=str(e), error_kind="network_blocked")
    except Exception as e:
        logger.error(f"Setup install failed: {e}", exc_info=True)
        # No known cause. Where Smart App Control is enforced it is the
        # likeliest one: it blocks unsigned programs that a package runs
        # while it installs (a beta tester's base env build died on
        # gdk-pixbuf's post-link step, 2026-11-12). Tag it so the wizard
        # points at that help section. The message stays as it is.
        kind = "smart_app_control" if smart_app_control_state() == "on" else None
        _install_state.finish(error=str(e), error_kind=kind)


class InstallEnvRequest(BaseModel):
    """
    Request body for POST /install-env.

    First-run setup posts the data type the user picked, which decides
    the detector and the envs installed. The drift-rebuild flow posts
    `force_envs` to wipe and recreate specific envs; useful when a
    bundled YAML moved on but the env on disk wasn't picked up.
    """

    force_envs: list[str] | None = None
    data_type: DataType = DEFAULT_DATA_TYPE

    @field_validator("force_envs")
    @classmethod
    def _only_shipped_envs(cls, names: list[str] | None) -> list[str] | None:
        """Each name becomes a folder that is deleted, so take no other."""
        unknown = set(names or ()) - set(shipped_env_names())
        if unknown:
            raise ValueError(f"Unknown environments: {sorted(unknown)}")
        return names


@router.post("/install-env", status_code=status.HTTP_202_ACCEPTED)
async def install_env(
    request: InstallEnvRequest | None = None,
) -> dict[str, str]:
    """
    Start setup (env + default-model downloads) in a background thread.
    Returns 202 immediately; progress is polled via /status. 409 if
    already running. Idempotent: each step no-ops when complete.

    With `force_envs` set, the listed envs are wiped and rebuilt before
    the regular install loop runs, regardless of whether they already
    exist. Used by the drift-rebuild button.
    """
    settings = get_settings()
    force_envs = tuple(request.force_envs or ()) if request else ()
    data_type = request.data_type if request else DEFAULT_DATA_TYPE

    # Skip-fast applies only when nothing is being forced. A force
    # request always triggers the install loop.
    if not force_envs and setup_complete(data_type):
        return {"status": "already_installed"}

    # Disk-space pre-flight. Unpacked env (~3 GB) plus default model
    # weights (~2 GB) plus pip working space pushes the real footprint
    # past 7 GB. Failing fast with a clear message beats a cryptic
    # OSError two minutes into a download.
    _check_disk_space(settings.user_data_dir, data_type)

    if not _install_state.start():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Install already in progress",
        )

    # Run blocking install in a thread so the event loop stays responsive.
    asyncio.create_task(
        asyncio.to_thread(_install_env_blocking, force_envs, data_type)
    )
    return {"status": "started"}


@router.post("/allow-no-revocation-check")
def allow_no_revocation_check() -> dict[str, str]:
    """
    Record that the user accepts building environments without a
    certificate revocation check, and return the file that records it.

    Its own endpoint rather than a flag on /install-env because the model
    preparation flow needs the same choice, and one endpoint keeps the
    two callers honest about what they are asking for. Writing it does
    not start anything: the caller retries its own build afterwards.
    """
    marker = allow_revocation_skip()
    return {"status": "allowed", "marker_path": str(marker)}


# Required free space at the user-data drive before the install starts.
# Headroom for one env (~3 GB) + default models (~2 GB) + pip working
# space, plus the same env headroom again for each further env this data
# type needs: underwater installs env-marine next to the base env, and a
# disk that fits one does not necessarily fit two.
_REQUIRED_FREE_BYTES = 7 * 1024**3
_PER_EXTRA_ENV_BYTES = 3 * 1024**3


def _required_free_bytes(data_type: DataType = DEFAULT_DATA_TYPE) -> int:
    return _REQUIRED_FREE_BYTES + _PER_EXTRA_ENV_BYTES * (len(_required_envs(data_type)) - 1)


def _check_disk_space(
    user_data_dir: Path, data_type: DataType = DEFAULT_DATA_TYPE
) -> None:
    """
    Raise HTTPException 507 (Insufficient Storage) if the volume backing
    the user data directory has less free space than this data type's
    install needs.

    Falls back silently if disk_usage isn't supported on the path (e.g.
    a network mount during edge-case Windows configurations); we'd
    rather attempt the install than block on a stat call that lies.
    """
    try:
        # If the dir doesn't exist yet, fall back to its first existing
        # ancestor — disk_usage needs a real path.
        target = user_data_dir
        while not target.exists():
            if target.parent == target:
                return
            target = target.parent
        free = shutil.disk_usage(target).free
    except OSError as e:
        logger.warning(
            f"Disk-space pre-flight could not stat {user_data_dir}: {e}; "
            f"proceeding without check"
        )
        return

    required = _required_free_bytes(data_type)
    if free < required:
        free_gb = free / 1024**3
        required_gb = required / 1024**3
        raise HTTPException(
            status_code=507,
            detail=(
                f"Not enough free disk space at {user_data_dir}. "
                f"Setup needs about {required_gb:.0f} GB free; "
                f"only {free_gb:.1f} GB available."
                f"{_legacy_disk_hint()}"
            ),
        )


def _legacy_disk_hint() -> str:
    """
    Extra sentence for the out-of-disk error naming a legacy AddaxAI, if
    one is installed.

    A legacy install is 10 to 30 GB and is very often what filled the
    disk. The remove-old-AddaxAI prompt only appears once setup has
    finished, so a user who cannot get past this error has no way to
    reach it and no reason to connect the two. Naming the folder turns a
    dead end into something they can act on.

    Best-effort: a hint must never turn a clear 507 into a 500, so a
    failed scan just means no hint. Same reasoning as the swallowed
    OSError above.
    """
    try:
        found = legacy_install.scan()
    except OSError as e:
        logger.warning(f"Legacy scan failed while building disk hint: {e}")
        return ""

    # Only the install roots, never the junction: it is a link with no
    # size, so naming it as "using several GB" would be wrong.
    roots = [p for p in (found.root, *found.manual) if p is not None]
    if not roots:
        return ""

    # "it" refers to the old install, not the folder, so the wording holds
    # up on the rare Windows machine that has two copies.
    return (
        " An older AddaxAI is still installed at "
        + ", ".join(str(p) for p in roots)
        + " and is using several GB. The new version does not need it, and "
        "your photos and results are not stored there. You can safely "
        "remove it and try again."
    )


# ---------------------------------------------------------------------------
# Reset application
#
# Wipes user data so the next launch starts from scratch (setup wizard runs
# again, models redeploy from bundle, env reinstalls). DB is preserved by
# default. The DB option uses a marker file consumed by the lifespan on the
# next launch so we don't have to fight SQLAlchemy's open connections here.
# ---------------------------------------------------------------------------

# Items wiped inline on POST /reset. None of these conflict with the
# running backend process: even if a worker is mid-write into a log or
# env, we're about to shut down anyway.
_WIPE_DIRS = (
    "logs", "envs", "models", "bin", "mamba", "thumbnails", "crash-dumps", "comparisons",
)
# The licence acceptance goes too: reset means a fresh install, and a
# fresh install asks again (app/ml/agpl_acceptance.py).
_WIPE_FILES = (".last-shutdown-clean", ".last-launch-status.json", AGPL_MARKER_FILENAME)

# Read by lifespan() before init_db() on the next launch.
DB_WIPE_MARKER = ".wipe-db-on-next-launch"


class ResetRequest(BaseModel):
    """Body for POST /api/setup/reset."""

    confirmation: str
    wipe_database: bool = False


class ResetResponse(BaseModel):
    """Summary of what got wiped, for the caller to log/display."""

    removed_dirs: list[str]
    removed_files: list[str]
    db_wipe_scheduled: bool


@router.post("/reset", response_model=ResetResponse)
def reset_application(req: ResetRequest) -> ResetResponse:
    """
    Wipe user data. Required confirmation string is the literal word
    "RESET" (case-sensitive) to avoid the dialog accidentally firing.

    Caller is expected to close the Electron app immediately afterwards
    so the next launch starts from a clean state.
    """
    if req.confirmation != "RESET":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Confirmation phrase did not match.",
        )

    settings = get_settings()
    user_data_dir = settings.user_data_dir

    removed_dirs: list[str] = []
    for name in _WIPE_DIRS:
        if safe_rmtree(user_data_dir / name):
            removed_dirs.append(name)

    removed_files: list[str] = []
    for name in _WIPE_FILES:
        if safe_rmtree(user_data_dir / name):
            removed_files.append(name)

    # Drop the cached EnvironmentManager so the next setup attempt rebuilds
    # one against the wiped filesystem. Without this, the cached manager
    # still points at the now-deleted ~/AddaxAI/bin/micromamba and the next
    # install crashes with ENOENT inside subprocess. Production normally
    # quits + relaunches after reset, but dev mode (uvicorn in a browser
    # tab) keeps the process alive, so the cache must be invalidated here.
    global _env_manager
    _env_manager = None

    db_wipe_scheduled = False
    if req.wipe_database:
        # Drop a marker file. The lifespan reads this before init_db()
        # on the next launch and removes the SQLite files there, where
        # no SQLAlchemy connection is open yet.
        marker = user_data_dir / DB_WIPE_MARKER
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("scheduled")
        db_wipe_scheduled = True
        logger.warning(
            "DB wipe scheduled via marker file. The next launch will "
            "delete addaxai.db before initializing the database."
        )

    logger.warning(
        f"Application reset: removed dirs={removed_dirs} files={removed_files} "
        f"db_wipe_scheduled={db_wipe_scheduled}"
    )

    return ResetResponse(
        removed_dirs=removed_dirs,
        removed_files=removed_files,
        db_wipe_scheduled=db_wipe_scheduled,
    )


# ---------------------------------------------------------------------------
# Legacy AddaxAI removal
#
# Offers to delete a legacy AddaxAI (v5 / v6) install so a machine that
# upgraded isn't left carrying two full copies. All the path knowledge lives
# in app/services/legacy_install.py; these endpoints are just the plumbing.
# ---------------------------------------------------------------------------

_RETRY_MESSAGE = (
    "Some files could not be removed. Close the old AddaxAI if it is "
    "running, then try again."
)


class _PurgeState:
    """In-memory state for the legacy-removal background task."""

    def __init__(self) -> None:
        self.in_progress: bool = False
        self.error: str | None = None
        self._lock = threading.Lock()

    def start(self) -> bool:
        """Return True if started, False if already running."""
        with self._lock:
            if self.in_progress:
                return False
            self.in_progress = True
            self.error = None
            return True

    def finish(self, error: str | None = None) -> None:
        with self._lock:
            self.in_progress = False
            self.error = error


_purge_state = _PurgeState()


class LegacyInstallStatus(BaseModel):
    """Presence and removal progress in one payload, polled at ~1.5s."""

    found: bool
    version: str | None
    removable_paths: list[str]
    manual_paths: list[str]
    removal_in_progress: bool
    removal_error: str | None


@router.get("/legacy-install", response_model=LegacyInstallStatus)
def get_legacy_install() -> LegacyInstallStatus:
    found = legacy_install.scan()
    return LegacyInstallStatus(
        found=found.found,
        version=found.version,
        removable_paths=[str(p) for p in found.removable],
        manual_paths=[str(p) for p in found.manual],
        removal_in_progress=_purge_state.in_progress,
        removal_error=_purge_state.error,
    )


@router.post("/legacy-install/remove", status_code=status.HTTP_202_ACCEPTED)
async def remove_legacy_install() -> dict[str, str]:
    """
    Delete the legacy install in the background.

    Deleting a legacy tree means hundreds of thousands of small files and
    takes minutes on Windows, so this can't block a request. The frontend
    polls GET /legacy-install until removal_in_progress clears.
    """
    if not _purge_state.start():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A removal is already running.",
        )

    # Same shape as install_env above: blocking work in a thread so the
    # event loop keeps serving the status poll that drives the dialog.
    asyncio.create_task(asyncio.to_thread(_remove_legacy_blocking))
    return {"status": "started"}


def _remove_legacy_blocking() -> None:
    try:
        survivors = legacy_install.remove()
        _purge_state.finish(_RETRY_MESSAGE if survivors else None)
    except Exception as e:
        logger.error(f"Legacy removal failed: {e}", exc_info=True)
        _purge_state.finish(f"Removal failed: {e}")
