"""Tests for the /api/ml endpoints."""

import json
import time
from unittest.mock import MagicMock, patch

import pytest

from app.ml.schemas.model_manifest import ModelManifest


def _set_startup_snapshot(client, snapshot: dict) -> None:
    """Stand in for the snapshot the startup catalog sync leaves.

    The real sync runs as a startup task and writes its own snapshot when
    it finishes, so wait for that first, or it overwrites this one.
    """
    deadline = time.monotonic() + 10
    while not hasattr(client.app.state, "model_updates"):
        assert time.monotonic() < deadline, "the startup catalog sync never finished"
        time.sleep(0.01)
    client.app.state.model_updates = snapshot


@pytest.fixture(autouse=True)
def mock_managers():
    """Patch _get_managers to return controllable mocks."""
    mock_manifest = MagicMock()
    mock_env = MagicMock()
    mock_storage = MagicMock()

    # Default: no models
    mock_manifest.get_detection_models.return_value = {}
    mock_manifest.get_classification_models.return_value = {}
    mock_manifest.get_embedding_models.return_value = {}

    with patch(
        "app.api.routers.ml_models._get_managers",
        return_value=(mock_manifest, mock_env, mock_storage),
    ):
        # Also patch module-level globals used by prepare endpoints
        with patch("app.api.routers.ml_models.manifest_manager", mock_manifest):
            with patch("app.api.routers.ml_models.model_storage", mock_storage):
                with patch("app.api.routers.ml_models.env_manager", mock_env):
                    yield mock_manifest, mock_env, mock_storage


def test_list_detection_models(client, mock_managers):
    mock_manifest, _, _ = mock_managers
    mock_manifest.get_detection_models.return_value = {}
    resp = client.get("/api/ml/models/detection")
    assert resp.status_code == 200
    assert resp.json() == []


def test_list_classification_models(client, mock_managers):
    mock_manifest, _, _ = mock_managers
    mock_manifest.get_classification_models.return_value = {}
    resp = client.get("/api/ml/models/classification")
    assert resp.status_code == 200
    # Always includes the "none" option
    data = resp.json()
    assert len(data) >= 1
    assert data[0]["model_id"] == "none"


def _manifest(**fields) -> ModelManifest:
    """A catalog entry with the required fields filled, the rest as given."""
    base = dict(
        model_id="X-1",
        friendly_name="A model",
        env="addaxai-base",
        model_fname="x.pt",
        description="Does a thing.",
        developer="Someone",
        info_url="https://example.org",
        min_app_version="7.0.1",
    )
    return ModelManifest(**{**base, **fields})


def test_full_image_classifier_flag_reaches_the_list(client, mock_managers):
    """The UI greys out the detector and its settings on this flag, and
    shows the example picture; both ride on the classification list."""
    mock_manifest, _, _ = mock_managers
    manifest = _manifest(
        model_id="FULL-1",
        friendly_name="Bucket cameras",
        region="americas",
        full_image_cls=True,
        example_images=[{"url": "https://example.org/bucket.jpg", "credit": "Someone, CC BY 4.0"}],
    )
    mock_manifest.get_classification_models.return_value = {"FULL-1": manifest}
    resp = client.get("/api/ml/models/classification")
    assert resp.status_code == 200
    model = next(m for m in resp.json() if m["model_id"] == "FULL-1")
    assert model["full_image_cls"] is True
    assert model["example_images"] == [
        {"url": "https://example.org/bucket.jpg", "credit": "Someone, CC BY 4.0"}
    ]


def test_detector_classes_and_domain_reach_the_list(client, mock_managers):
    """The model sheet shows what a detector finds and what footage it is
    for, straight from the catalog: a detector has no taxonomy to ask."""
    mock_manifest, _, _ = mock_managers
    manifest = _manifest(
        model_id="SHARK-1",
        friendly_name="Sharks",
        env="marine",
        classes=["elasmobranch"],
        domain="underwater",
        release_date="2024-06",
    )
    mock_manifest.get_detection_models.return_value = {"SHARK-1": manifest}
    resp = client.get("/api/ml/models/detection")
    assert resp.status_code == 200
    model = next(m for m in resp.json() if m["model_id"] == "SHARK-1")
    assert model["classes"] == ["elasmobranch"]
    assert model["domain"] == "underwater"
    assert model["release_date"] == "2024-06"


def test_a_classifier_carries_its_domain_but_no_classes(client, mock_managers):
    """Classifiers name their classes through the taxonomy endpoint, so
    the list says null there, not an empty list. Their domain reaches the
    list: the setup forms filter the classifier picker by data type."""
    mock_manifest, _, _ = mock_managers
    mock_manifest.get_classification_models.return_value = {
        "X-1": _manifest(region="global", domain="camera_trap"),
    }
    resp = client.get("/api/ml/models/classification")
    model = next(m for m in resp.json() if m["model_id"] == "X-1")
    assert model["classes"] is None
    assert model["domain"] == "camera_trap"
    assert model["example_images"] == []


def test_the_taxonomy_offers_every_class_of_the_model(client, mock_managers):
    """The species selection and the relabel picker read this tree, and
    both list a model's "blank" or "false detection" like any species:
    unticking it in the selection works the way unticking a fox does,
    and relabelling to it is what the X key does."""
    from app.core.config import get_settings

    mock_manifest, _, _ = mock_managers
    mock_manifest.get_model.return_value = _manifest(
        model_id="TAX-1", model_category="classification"
    )
    model_dir = get_settings().models_dir / "cls" / "TAX-1"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "taxonomy.csv").write_text(
        "model_class,class,order,family,genus,species\n"
        "leopard,mammalia,carnivora,felidae,panthera,pardus\n"
        "blank,,,,,\n"
        "false detection,,,,,\n"
    )

    resp = client.get("/api/ml/models/TAX-1/taxonomy")

    assert resp.status_code == 200
    assert sorted(resp.json()["all_classes"]) == ["blank", "false detection", "leopard"]


def test_list_embedding_models(client, mock_managers):
    mock_manifest, _, _ = mock_managers
    mock_manifest.get_embedding_models.return_value = {}
    resp = client.get("/api/ml/models/embedding")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) >= 1
    assert data[0]["model_id"] == "none"


def test_get_model_status_ready(client, mock_managers):
    mock_manifest, mock_env, mock_storage = mock_managers
    manifest = MagicMock()
    manifest.model_id = "test-model"
    manifest.friendly_name = "Test Model"
    manifest.env = "test-env"
    mock_manifest.get_model.return_value = manifest
    mock_storage.check_weights_ready.return_value = True
    mock_storage.get_weights_size.return_value = 100.0
    mock_env.envs_dir = MagicMock()
    env_path = MagicMock()
    env_path.exists.return_value = True
    mock_env.envs_dir.__truediv__ = MagicMock(return_value=env_path)
    mock_env._validate_env.return_value = True

    resp = client.get("/api/ml/models/test-model/status")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ready"


def test_get_model_status_needs_weights(client, mock_managers):
    mock_manifest, mock_env, mock_storage = mock_managers
    manifest = MagicMock()
    manifest.model_id = "test-model"
    manifest.friendly_name = "Test Model"
    manifest.env = "test-env"
    mock_manifest.get_model.return_value = manifest
    mock_storage.check_weights_ready.return_value = False
    mock_storage.get_weights_size.return_value = None
    mock_env.envs_dir = MagicMock()
    env_path = MagicMock()
    env_path.exists.return_value = True
    mock_env.envs_dir.__truediv__ = MagicMock(return_value=env_path)
    mock_env._validate_env.return_value = True

    resp = client.get("/api/ml/models/test-model/status")
    assert resp.status_code == 200
    assert resp.json()["status"] == "needs_weights"


def test_get_model_status_not_found(client, mock_managers):
    mock_manifest, _, _ = mock_managers
    mock_manifest.get_model.side_effect = ValueError("Model not found")
    resp = client.get("/api/ml/models/nonexistent/status")
    assert resp.status_code == 404


def test_prepare_model(client, mock_managers):
    mock_manifest, _, _ = mock_managers
    manifest = MagicMock()
    manifest.model_id = "test-model"
    mock_manifest.get_model.return_value = manifest
    with patch("app.api.routers.ml_models.ws_manager"):
        resp = client.post("/api/ml/models/test-model/prepare")
    assert resp.status_code == 200
    assert resp.json()["task_id"] == "test-model"


@pytest.fixture
def own_data_dir(tmp_path, monkeypatch):
    """The acceptance marker lands here, never in the real ~/AddaxAI."""
    monkeypatch.setenv("ADDAXAI_USER_DATA_DIR", str(tmp_path))
    return tmp_path


def _ultralytics_model(mock_manifest) -> MagicMock:
    manifest = MagicMock()
    manifest.model_id = "SHARKTRACK-1-0"
    manifest.env = "ultralytics"
    mock_manifest.get_model.return_value = manifest
    return manifest


def test_prepare_refuses_an_ultralytics_model_until_the_licence_is_accepted(
    client, mock_managers, own_data_dir
):
    """409 with an error_kind the UI turns into the licence step, and no
    worker registered, so nothing is downloaded or built."""
    _ultralytics_model(mock_managers[0])
    with patch("app.api.routers.ml_models.ws_manager") as ws:
        resp = client.post("/api/ml/models/SHARKTRACK-1-0/prepare")
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["error_kind"] == "agpl_acceptance_required"
    assert "SHARKTRACK-1-0" in detail["message"] and "AGPL-3.0" in detail["message"]
    ws.register_start.assert_not_called()


def test_prepare_proceeds_once_the_licence_is_accepted(client, mock_managers, own_data_dir):
    _ultralytics_model(mock_managers[0])
    accepted = client.post("/api/ml/accept-agpl")
    assert accepted.status_code == 200
    assert accepted.json()["status"] == "accepted"
    assert (own_data_dir / ".agpl-accepted").is_file()
    # Asking twice is harmless.
    assert client.post("/api/ml/accept-agpl").status_code == 200

    with patch("app.api.routers.ml_models.ws_manager") as ws:
        resp = client.post("/api/ml/models/SHARKTRACK-1-0/prepare")
    assert resp.status_code == 200
    ws.register_start.assert_called_once()


def test_prepare_of_an_ordinary_model_asks_nothing(client, mock_managers, own_data_dir):
    manifest = _ultralytics_model(mock_managers[0])
    manifest.env = "addaxai-base"
    with patch("app.api.routers.ml_models.ws_manager"):
        resp = client.post("/api/ml/models/SHARKTRACK-1-0/prepare")
    assert resp.status_code == 200
    assert not (own_data_dir / ".agpl-accepted").exists()


def test_the_weights_only_and_env_only_routes_are_gone(client, mock_managers):
    """They had no caller and would have been two more doors past the
    licence step; prepare is the only one."""
    routes = {getattr(r, "path", None) for r in client.app.routes}
    assert "/api/ml/models/{model_id}/prepare-weights" not in routes
    assert "/api/ml/models/{model_id}/prepare-env" not in routes


def test_prepare_model_not_found(client, mock_managers):
    mock_manifest, _, _ = mock_managers
    mock_manifest.get_model.side_effect = ValueError("Model not found")
    resp = client.post("/api/ml/models/nonexistent/prepare")
    assert resp.status_code == 404


# --- POST /api/ml/models/{id}/update ---------------------------------------


def test_update_model_returns_the_files_it_refreshed(client, mock_managers):
    _, _, mock_storage = mock_managers
    mock_storage.update_stale_files.return_value = ["inference.py", "taxonomy.csv"]

    resp = client.post("/api/ml/models/test-model/update")

    assert resp.status_code == 200
    body = resp.json()
    assert body["updated_files"] == ["inference.py", "taxonomy.csv"]
    assert body["model_id"] == "test-model"


def test_update_model_when_already_in_sync(client, mock_managers):
    """Nothing to do is a success, not an error."""
    _, _, mock_storage = mock_managers
    mock_storage.update_stale_files.return_value = []

    resp = client.post("/api/ml/models/test-model/update")

    assert resp.status_code == 200
    assert resp.json()["updated_files"] == []


def test_update_model_unknown_model(client, mock_managers):
    mock_manifest, _, _ = mock_managers
    mock_manifest.get_model.side_effect = ValueError("Model not found")
    resp = client.post("/api/ml/models/nonexistent/update")
    assert resp.status_code == 404


def test_update_model_not_installed(client, mock_managers):
    _, _, mock_storage = mock_managers
    mock_storage.update_stale_files.side_effect = FileNotFoundError("no weights")
    resp = client.post("/api/ml/models/test-model/update")
    assert resp.status_code == 409


def test_update_model_offline(client, mock_managers):
    _, _, mock_storage = mock_managers
    mock_storage.update_stale_files.side_effect = ConnectionError("offline")
    resp = client.post("/api/ml/models/test-model/update")
    assert resp.status_code == 503


def test_update_model_file_in_use(client, mock_managers):
    """Windows refusing to replace a file a running analysis holds open."""
    _, _, mock_storage = mock_managers
    mock_storage.update_stale_files.side_effect = PermissionError("in use")
    resp = client.post("/api/ml/models/test-model/update")
    assert resp.status_code == 409
    assert "running analysis" in resp.json()["detail"]


def test_update_model_download_failure(client, mock_managers):
    _, _, mock_storage = mock_managers
    mock_storage.update_stale_files.side_effect = RuntimeError("download failed")
    resp = client.post("/api/ml/models/test-model/update")
    assert resp.status_code == 500


def test_update_model_refuses_while_a_download_runs(client, mock_managers):
    """Two writers in the same model directory is never worth allowing."""
    from app.api.routers import ml_models

    _, _, mock_storage = mock_managers
    ml_models._active_prepares.add("test-model")
    try:
        resp = client.post("/api/ml/models/test-model/update")
    finally:
        ml_models._active_prepares.discard("test-model")

    assert resp.status_code == 409
    mock_storage.update_stale_files.assert_not_called()


def test_update_model_clears_the_startup_snapshot(client, mock_managers):
    """
    /api/ml/updates serves a snapshot taken at startup, so without this a
    window reload would offer an update that already happened.
    """
    _, _, mock_storage = mock_managers
    mock_storage.update_stale_files.return_value = ["inference.py"]
    _set_startup_snapshot(client, {
        "drifted_models": [
            {"model_id": "test-model", "friendly_name": "T", "emoji": "x"},
            {"model_id": "other-model", "friendly_name": "O", "emoji": "y"},
        ]
    })

    client.post("/api/ml/models/test-model/update")

    remaining = client.app.state.model_updates["drifted_models"]
    assert [m["model_id"] for m in remaining] == ["other-model"]


def test_redownload_endpoint_is_gone(client, mock_managers):
    """
    The old fire-and-forget contract is retired, not aliased, so a stale
    client fails loudly rather than silently doing nothing.

    Which 4xx it is depends on the environment, so this asserts the route
    is absent rather than pinning a status code. `main.create_app` only
    mounts the SPA catch-all (`GET /{full_path:path}`) when
    `frontend/dist` exists: with a built frontend the path matches that
    GET route and POST gives 405, without one there is no match at all
    and it is 404. This used to assert 405, which passed for anyone who
    had run a frontend build and failed in CI, where the backend job
    never builds it.
    """
    routes = {
        getattr(r, "path", None) for r in client.app.routes
    }
    assert "/api/ml/models/{model_id}/redownload" not in routes

    resp = client.post("/api/ml/models/test-model/redownload")
    assert resp.status_code in (404, 405)


def test_updates_recomputes_env_drift(client):
    """
    A rebuilt environment must stop being reported straight away.

    The startup snapshot said "drifted". Rebuilding the env rewrites the
    YAML-hash sentinel, but the snapshot kept saying "drifted" until the
    next launch, so reloading the window told the user to rebuild what
    they had just rebuilt.
    """
    _set_startup_snapshot(client, {
        "new_models": [],
        "drifted_models": [],
        "drifted_envs": [{"env_name": "addaxai-base"}],
        "checked_at": "2026-08-18T12:00:00+00:00",
    })

    with patch(
        "app.api.routers.ml_models.find_drifted_envs", return_value=[]
    ):
        body = client.get("/api/ml/updates").json()

    assert body["drifted_envs"] == []
    assert body["checked_at"] == "2026-08-18T12:00:00+00:00"


def test_updates_reports_an_env_that_drifted_after_startup(client):
    """The other direction: the snapshot is not a ceiling either."""
    _set_startup_snapshot(client, {
        "new_models": [],
        "drifted_models": [],
        "drifted_envs": [],
        "checked_at": "2026-08-18T12:00:00+00:00",
    })

    with patch(
        "app.api.routers.ml_models.find_drifted_envs",
        return_value=[{"env_name": "pytorch"}],
    ):
        body = client.get("/api/ml/updates").json()

    assert body["drifted_envs"] == [{"env_name": "pytorch"}]


def test_updates_honours_the_disable_switch(client):
    """
    ADDAXAI_DISABLE_MODEL_UPDATES turns off the whole notice, so env
    drift must not sneak past it on its own.
    """
    _set_startup_snapshot(client, {
        "new_models": [],
        "drifted_envs": [],
        "checked_at": None,
        "disabled": True,
    })

    with patch(
        "app.api.routers.ml_models.find_drifted_envs",
        return_value=[{"env_name": "pytorch"}],
    ) as spy:
        body = client.get("/api/ml/updates").json()

    spy.assert_not_called()
    assert body["drifted_envs"] == []


def test_updates_does_not_mutate_the_startup_snapshot(client):
    """
    The recomputed list is returned, not written back: the snapshot is
    what the startup log line described, and the model half of it must
    keep meaning "as of launch".
    """
    state = {
        "new_models": [],
        "drifted_models": [],
        "drifted_envs": [{"env_name": "addaxai-base"}],
        "checked_at": None,
    }
    _set_startup_snapshot(client, state)

    with patch(
        "app.api.routers.ml_models.find_drifted_envs", return_value=[]
    ):
        client.get("/api/ml/updates")

    assert state["drifted_envs"] == [{"env_name": "addaxai-base"}]


# --- the /api/ml/updates snapshot -------------------------------------------


def test_forget_model_update_drops_only_that_model():
    """The startup snapshot lives until the next launch, so both the update
    route (drifted_models) and a finished prepare (new_models) take their
    model out of it, or a window reload announces it again."""
    from types import SimpleNamespace

    from app.api.routers.ml_models import _forget_model_update

    state = SimpleNamespace(
        model_updates={
            "new_models": [{"model_id": "A"}, {"model_id": "B"}],
            "drifted_models": [{"model_id": "A"}],
        }
    )
    _forget_model_update(state, "new_models", "A")
    assert state.model_updates["new_models"] == [{"model_id": "B"}]
    assert state.model_updates["drifted_models"] == [{"model_id": "A"}]

    # Nothing to forget: no snapshot yet, or no state at all.
    _forget_model_update(SimpleNamespace(), "new_models", "A")
    _forget_model_update(None, "new_models", "A")


def test_prepare_model_hands_the_app_state_to_the_task(client, mock_managers):
    mock_manifest, _, _ = mock_managers
    manifest = MagicMock()
    manifest.model_id = "test-model"
    mock_manifest.get_model.return_value = manifest
    with patch("app.api.routers.ml_models.ws_manager") as ws, patch(
        "app.api.routers.ml_models._prepare_model_task"
    ) as task:
        task.return_value = MagicMock()
        resp = client.post("/api/ml/models/test-model/prepare")
        assert resp.status_code == 200
        start = ws.register_start.call_args.args[1]
        start()
    # (model_id, manifest, task_id, app_state): the snapshot lives on app.state.
    assert task.call_args.args[0] == "test-model"
    assert hasattr(task.call_args.args[3], "model_updates") or task.call_args.args[3] is not None



def _write_manifest(models_dir, model_id: str, env: str) -> None:
    model_dir = models_dir / "det" / model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "manifest.json").write_text(json.dumps({
        "model_id": model_id, "friendly_name": model_id, "env": env,
        "model_fname": "w.pt", "description": "", "developer": "d",
        "info_url": "https://example.org", "min_app_version": "7.0.1",
    }))


def test_the_licence_gate_sees_a_model_that_moved_env_once_the_catalog_syncs(
    client, own_data_dir, tmp_path
):
    """The first launch after an update: the model list is read while the
    manifest on disk still has the old env, then the catalog sync moves the
    model to env-ultralytics. Until 2026-11-10 the router kept the old env
    until the next launch, so prepare skipped the licence step."""
    from app.api.routers import ml_models
    from app.ml.manifest_manager import ManifestManager

    models_dir = tmp_path / "models"
    _write_manifest(models_dir, "MD1000-SORREL-0-0", "addaxai-base")
    with patch.object(ml_models, "manifest_manager", ManifestManager(models_dir)), \
            patch("app.api.routers.ml_models.ws_manager"):
        assert client.post("/api/ml/models/MD1000-SORREL-0-0/prepare").status_code == 200

        _write_manifest(models_dir, "MD1000-SORREL-0-0", "ultralytics")  # the sync
        ml_models.refresh_manifest_cache()

        resp = client.post("/api/ml/models/MD1000-SORREL-0-0/prepare")
        assert resp.status_code == 409
        assert resp.json()["detail"]["error_kind"] == "agpl_acceptance_required"


@pytest.mark.parametrize("sync_fails", [False, True])
async def test_the_startup_sync_refreshes_the_ml_router_cache(monkeypatch, sync_fails):
    """After the sync, whether it succeeded or failed partway (it may
    already have rewritten some manifests), the router re-reads them."""
    from types import SimpleNamespace

    from app import main

    async def sync(self):
        if sync_fails:
            raise RuntimeError("catalog unreachable")
        return {"new_models": [], "refreshed_models": [], "drifted_models": [],
                "drifted_envs": []}

    calls = []
    monkeypatch.setattr(main.ModelCatalogUpdater, "sync", sync)
    monkeypatch.setattr(main, "refresh_manifest_cache", lambda: calls.append(1))
    monkeypatch.setattr(
        main, "get_settings",
        lambda: SimpleNamespace(disable_model_updates=False, model_catalog_url="x"),
    )
    await main.update_model_catalog(SimpleNamespace(state=SimpleNamespace()))
    assert calls == [1]


async def test_the_disable_switch_still_writes_the_manifests_but_reports_nothing(monkeypatch):
    """ADDAXAI_DISABLE_MODEL_UPDATES turns off the network, not the sync:
    the manifests are what make a model exist. The update notice stays
    off, so a model new in this version is not announced on a machine
    that may not reach HuggingFace."""
    from types import SimpleNamespace

    from app import main

    built_offline = []

    async def sync(self):
        built_offline.append(self.offline)
        return {"new_models": [{"model_id": "NEW"}], "refreshed_models": [],
                "drifted_models": [], "drifted_envs": []}

    calls = []
    monkeypatch.setattr(main.ModelCatalogUpdater, "sync", sync)
    monkeypatch.setattr(main, "refresh_manifest_cache", lambda: calls.append(1))
    monkeypatch.setattr(
        main, "get_settings",
        lambda: SimpleNamespace(disable_model_updates=True, model_catalog_url="x"),
    )
    app = SimpleNamespace(state=SimpleNamespace())
    await main.update_model_catalog(app)

    assert built_offline == [True]
    assert app.state.model_updates["disabled"] is True
    assert app.state.model_updates["new_models"] == []
    assert calls == [1]


async def test_the_disable_switch_holds_when_the_sync_fails(monkeypatch):
    """GET /api/ml/updates checks env drift unless `disabled` is set, so a
    failed sync must not drop the switch."""
    from types import SimpleNamespace

    from app import main

    async def sync(self):
        raise RuntimeError("models folder is read only")

    monkeypatch.setattr(main.ModelCatalogUpdater, "sync", sync)
    monkeypatch.setattr(main, "refresh_manifest_cache", lambda: None)
    monkeypatch.setattr(
        main, "get_settings",
        lambda: SimpleNamespace(disable_model_updates=True, model_catalog_url="x"),
    )
    app = SimpleNamespace(state=SimpleNamespace())
    await main.update_model_catalog(app)

    assert app.state.model_updates["disabled"] is True


@pytest.mark.parametrize(
    ("sac_value", "hinted"), [(1, True), (0, False), (2, False), (None, False)]
)
async def test_a_failed_env_build_names_smart_app_control_only_where_enforced(
    monkeypatch, mock_managers, sac_value, hinted
):
    """An env build that dies for no known reason names SAC, as analysis
    failures do, because SAC blocking a package's post-link program is
    the likeliest cause (beta report 2026-11-18)."""
    from unittest.mock import AsyncMock

    from app.api.routers import ml_models
    from app.utils import windows_security

    _, mock_env, mock_storage = mock_managers
    mock_storage.check_weights_ready.return_value = True
    mock_env._validate_env.return_value = False
    mock_env.get_or_create_env.side_effect = RuntimeError(
        "failed to execute pre/post link script for gdk-pixbuf"
    )
    monkeypatch.setattr(windows_security, "_read_policy_value", lambda: sac_value)
    ws = MagicMock(send_progress=AsyncMock(), send_error=AsyncMock())
    monkeypatch.setattr(ml_models, "ws_manager", ws)

    manifest = MagicMock(env="ultralytics")
    await ml_models._prepare_model_task("MD1000-SORREL-0-0", manifest, "task-sac")

    message = ws.send_error.await_args.args[1]
    assert message.startswith("Preparation failed: failed to execute pre/post link script")
    assert ("Smart App Control" in message) is hinted
