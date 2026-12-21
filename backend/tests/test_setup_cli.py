"""
Tests for the scripted setup CLI (app/setup_cli.py) and the run_setup
refactor it leans on. Everything network- or disk-heavy is stubbed:
these tests pin the dispatch, skip-fast, and failure wiring, not the
downloads themselves.
"""

import shutil
from types import SimpleNamespace

import pytest

from app import setup_cli
from app.api.routers import setup as setup_router


@pytest.fixture(autouse=True)
def isolated_user_data_dir(monkeypatch, tmp_path):
    """Point the data dir at a throwaway dir so no test touches ~/AddaxAI."""
    monkeypatch.setenv("ADDAXAI_USER_DATA_DIR", str(tmp_path))
    return tmp_path


def test_run_cli_skips_base_setup_when_complete(monkeypatch, capsys):
    monkeypatch.setattr(setup_router, "setup_complete", lambda: True)
    monkeypatch.setattr(
        setup_router,
        "run_setup",
        lambda *a, **k: pytest.fail("run_setup must not run"),
    )

    assert setup_cli.run_cli(["--setup"]) == 0
    out = capsys.readouterr().out
    assert "already present" in out
    assert "Setup complete" in out


def test_run_cli_unknown_model_fails_before_downloading(monkeypatch, capsys):
    monkeypatch.setattr(setup_router, "setup_complete", lambda: True)
    monkeypatch.setattr(setup_cli, "_sync_catalog", lambda: None)

    from app.ml.manifest_manager import ManifestManager

    monkeypatch.setattr(
        ManifestManager,
        "load_manifests",
        lambda self, force_refresh=False: {},
    )

    assert setup_cli.run_cli(["--setup", "NOPE-v1"]) == 1
    assert "Unknown model" in capsys.readouterr().err


def test_run_cli_treats_non_flag_args_as_model_ids(monkeypatch):
    monkeypatch.setattr(setup_router, "setup_complete", lambda: True)
    monkeypatch.setattr(setup_cli, "_sync_catalog", lambda: None)
    monkeypatch.setattr(
        setup_cli,
        "_resolve_models",
        lambda ids: [SimpleNamespace(model_id=i, env="pytorch") for i in ids],
    )

    seen: list[list[str]] = []
    monkeypatch.setattr(
        setup_cli, "_install_models", lambda ms: seen.append([m.model_id for m in ms])
    )

    assert setup_cli.run_cli(["--setup", "A-v1", "B-v2"]) == 0
    assert seen == [["A-v1", "B-v2"]]


def _ultralytics_model_requested(monkeypatch) -> list[list[str]]:
    """The CLI asked for SharkTrack; returns what got installed."""
    monkeypatch.setattr(setup_router, "setup_complete", lambda: True)
    monkeypatch.setattr(setup_cli, "_sync_catalog", lambda: None)
    monkeypatch.setattr(
        setup_cli,
        "_resolve_models",
        lambda ids: [SimpleNamespace(model_id=i, env="ultralytics") for i in ids],
    )
    seen: list[list[str]] = []
    monkeypatch.setattr(
        setup_cli, "_install_models", lambda ms: seen.append([m.model_id for m in ms])
    )
    return seen


def test_run_cli_refuses_an_ultralytics_model_without_the_flag(monkeypatch, capsys):
    """The scripted form of the licence step: stop before any download and
    say which model and which flag."""
    seen = _ultralytics_model_requested(monkeypatch)
    monkeypatch.setattr(
        setup_router, "run_setup", lambda *a, **k: pytest.fail("no setup without the flag")
    )

    assert setup_cli.run_cli(["--setup", "SHARKTRACK-1-0"]) == 1
    err = capsys.readouterr().err
    assert "SHARKTRACK-1-0" in err and "AGPL-3.0" in err and "--accept-agpl" in err
    assert seen == []


def test_run_cli_accept_flag_records_then_installs(
    monkeypatch, capsys, isolated_user_data_dir
):
    seen = _ultralytics_model_requested(monkeypatch)

    assert setup_cli.run_cli(["--setup", "SHARKTRACK-1-0", "--accept-agpl"]) == 0
    assert seen == [["SHARKTRACK-1-0"]]
    assert (isolated_user_data_dir / ".agpl-accepted").is_file()
    assert "Recorded acceptance" in capsys.readouterr().out
    # Remembered: the next run needs no flag.
    assert setup_cli.run_cli(["--setup", "SHARKTRACK-1-0"]) == 0


def test_list_models_prints_catalog(monkeypatch, capsys):
    monkeypatch.setattr(setup_cli, "_sync_catalog", lambda: None)

    from app.ml.manifest_manager import ManifestManager

    fake = SimpleNamespace(
        model_id="X-v1",
        model_category="classification",
        friendly_name="Model X",
    )
    monkeypatch.setattr(
        ManifestManager,
        "load_manifests",
        lambda self, force_refresh=False: {"X-v1": fake},
    )

    assert setup_cli.run_cli(["--list-models"]) == 0
    out = capsys.readouterr().out
    assert "X-v1" in out
    assert "Model X" in out


def test_list_models_empty_catalog_fails(monkeypatch, capsys):
    monkeypatch.setattr(setup_cli, "_sync_catalog", lambda: None)

    from app.ml.manifest_manager import ManifestManager

    monkeypatch.setattr(
        ManifestManager,
        "load_manifests",
        lambda self, force_refresh=False: {},
    )

    assert setup_cli.run_cli(["--list-models"]) == 1
    assert "No models found" in capsys.readouterr().err


def test_run_setup_noop_when_everything_present(monkeypatch, tmp_path):
    for spec in setup_router._DEFAULT_MODELS["camera_trap"]:
        weight = (
            tmp_path / "models" / spec["type_dir"] / spec["model_id"] / spec["model_fname"]
        )
        weight.parent.mkdir(parents=True)
        weight.write_bytes(b"x")
    monkeypatch.setattr(setup_router, "_env_present", lambda name=None: True)
    monkeypatch.setattr(
        setup_router,
        "_get_env_manager",
        lambda: SimpleNamespace(envs_dir=tmp_path / "envs"),
    )

    calls: list[tuple[str, float]] = []
    setup_router.run_setup(lambda msg, prog: calls.append((msg, prog)))
    assert calls == []


def test_run_cli_updates_an_outdated_env_of_a_complete_setup(monkeypatch, capsys):
    """An env that starts but holds another megadetector than its recipe
    passes the app's own start check, so the app opens and asks later. A
    scripted setup exists to spare users that download, so it rebuilds
    such an env through the same path as "Update now"."""
    calls: list[tuple] = []
    monkeypatch.setattr(setup_router, "setup_complete", lambda: True)
    monkeypatch.setattr(setup_router, "outdated_envs", lambda: ("addaxai-base",))
    monkeypatch.setattr(setup_router, "_check_disk_space", lambda path: None)
    monkeypatch.setattr(
        setup_router, "run_setup", lambda cb, force_envs=(): calls.append(force_envs)
    )

    assert setup_cli.run_cli(["--setup"]) == 0
    assert calls == [("addaxai-base",)]
    assert "already present" not in capsys.readouterr().out


def test_outdated_envs_are_the_ones_that_start_but_no_model_may_use(monkeypatch, tmp_path):
    envs = tmp_path / "envs"
    for name in ("env-addaxai-base", "env-marine"):
        (envs / name).mkdir(parents=True)
    em = SimpleNamespace(
        envs_dir=envs,
        env_boots=lambda p: True,
        _validate_env=lambda p: p.name != "env-addaxai-base",
    )
    monkeypatch.setattr(setup_router, "_get_env_manager", lambda: em)
    monkeypatch.setattr(setup_router, "_required_envs", lambda dt=None: ("addaxai-base", "marine"))
    monkeypatch.setattr(setup_router, "_env_present", lambda name: True)

    assert setup_router.outdated_envs() == ("addaxai-base",)


def test_install_env_blocking_success_passes_force_envs(monkeypatch):
    calls: list[tuple] = []
    monkeypatch.setattr(
        setup_router,
        "run_setup",
        lambda cb, force_envs=(), data_type="camera_trap": calls.append(force_envs),
    )

    setup_router._install_env_blocking(("pytorch",))
    assert calls == [("pytorch",)]
    assert setup_router._install_state.error is None
    assert setup_router._install_state.in_progress is False


def test_install_env_blocking_records_error(monkeypatch):
    def boom(cb, force_envs=(), data_type="camera_trap"):
        raise RuntimeError("boom")

    monkeypatch.setattr(setup_router, "run_setup", boom)

    setup_router._install_env_blocking()
    assert setup_router._install_state.error == "boom"
    assert setup_router._install_state.in_progress is False


# Replacing the base env. A rebuild once deleted the env in place, stopped
# at a locked file and reported success over a half-deleted env without
# exiftool (Windows beta report, 2026-11-04). These pin that run_setup
# replaces through retire_env, never swallows its failure, and treats a
# base env without exiftool as one to replace.


def _models_installed(tmp_path):
    for spec in setup_router._DEFAULT_MODELS["camera_trap"]:
        weight = (
            tmp_path / "models" / spec["type_dir"] / spec["model_id"] / spec["model_fname"]
        )
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(b"x")


class _StubEnvManager:
    """Records what run_setup retires and builds; `refuse` makes the
    retire fail the way a locked env does on Windows."""

    def __init__(self, envs_dir, refuse=False):
        self.envs_dir = envs_dir
        self.refuse = refuse
        self.retired = []
        self.built = []

    def retire_env(self, path):
        if self.refuse:
            raise RuntimeError("Windows refused to move the old environment aside")
        self.retired.append(path)
        shutil.rmtree(path)

    def get_or_create_env(self, manifest, cb):
        self.built.append(manifest.env)


def _base_env(tmp_path):
    env = tmp_path / "envs" / "env-addaxai-base"
    env.mkdir(parents=True)
    return env


def test_run_setup_force_rebuild_raises_when_the_env_cannot_be_moved(
    monkeypatch, tmp_path
):
    """The failure that used to be logged and ignored now ends the
    install, so the modal shows it instead of 'Environment updated'."""
    _models_installed(tmp_path)
    env = _base_env(tmp_path)
    em = _StubEnvManager(tmp_path / "envs", refuse=True)
    monkeypatch.setattr(setup_router, "_get_env_manager", lambda: em)
    monkeypatch.setattr(setup_router, "_env_present", lambda name=None: True)

    setup_router._install_env_blocking(("addaxai-base",))

    assert "move the old environment aside" in setup_router._install_state.error
    assert em.built == []
    assert env.is_dir()


def test_run_setup_force_rebuild_retires_then_builds(monkeypatch, tmp_path):
    _models_installed(tmp_path)
    env = _base_env(tmp_path)
    em = _StubEnvManager(tmp_path / "envs")
    monkeypatch.setattr(setup_router, "_get_env_manager", lambda: em)
    # Present until it is moved away, like the real check.
    monkeypatch.setattr(setup_router, "_env_present", lambda name=None: env.exists())

    setup_router.run_setup(lambda msg, prog: None, ("addaxai-base",))

    assert em.retired == [env]
    assert em.built == ["addaxai-base"]


def test_run_setup_replaces_an_incomplete_base_env(monkeypatch, tmp_path):
    """No force: a base env that fails the presence check (it boots but
    lost exiftool) is moved away and rebuilt, not reused."""
    _models_installed(tmp_path)
    env = _base_env(tmp_path)
    em = _StubEnvManager(tmp_path / "envs")
    monkeypatch.setattr(setup_router, "_get_env_manager", lambda: em)
    monkeypatch.setattr(setup_router, "_env_present", lambda name=None: False)

    setup_router.run_setup(lambda msg, prog: None)

    assert em.retired == [env]
    assert em.built == ["addaxai-base"]


def test_run_setup_leaves_a_healthy_base_env_alone(monkeypatch, tmp_path):
    _models_installed(tmp_path)
    _base_env(tmp_path)
    em = _StubEnvManager(tmp_path / "envs")
    monkeypatch.setattr(setup_router, "_get_env_manager", lambda: em)
    monkeypatch.setattr(setup_router, "_env_present", lambda name=None: True)

    setup_router.run_setup(lambda msg, prog: None)

    assert em.retired == []
    assert em.built == []


@pytest.mark.parametrize("missing", [None, "exiftool", "ffmpeg"])
def test_env_present_requires_the_base_envs_binaries(monkeypatch, tmp_path, missing):
    """The boot probe cannot see exiftool or ffmpeg, so a base env that
    boots without one of them must still read as not installed: one that
    lost its bin/, or one built before 7.20.0, which has no ffmpeg and
    cannot analyse a video."""
    from app.utils.exiftool_bin import bundled_exiftool_path
    from app.utils.ffmpeg_bin import bundled_ffmpeg_path

    env = _base_env(tmp_path)
    binaries = {"exiftool": bundled_exiftool_path(env), "ffmpeg": bundled_ffmpeg_path(env)}
    for name, path in binaries.items():
        if name != missing:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")
    em = SimpleNamespace(envs_dir=tmp_path / "envs", env_boots=lambda p: True)
    monkeypatch.setattr(setup_router, "_get_env_manager", lambda: em)

    assert setup_router._env_present() is (missing is None)


def test_only_the_base_env_is_asked_for_its_binaries(monkeypatch, tmp_path):
    """exiftool ships in the base env alone. Asking it of env-marine or
    env-ultralytics would read every built one as missing, so setup would
    rebuild it on every run. ffmpeg is not asked of them either: they are
    new in 7.20.0, so none exists without it."""
    marine = tmp_path / "envs" / "env-marine"
    marine.mkdir(parents=True)
    em = SimpleNamespace(envs_dir=tmp_path / "envs", env_boots=lambda p: True)
    monkeypatch.setattr(setup_router, "_get_env_manager", lambda: em)

    assert setup_router._env_present("marine") is True
