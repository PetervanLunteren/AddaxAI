"""Shared by the tests that call the similarity script in-process.

The script runs as a subprocess in production, in env-addaxai-base, where
FAISS is installed and its own folder is on ``sys.path``. Here it is
called directly, so these fixtures supply what that environment supplies.
"""

import sys
import types
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.base import Base
from app.models.detection_embedding import DetectionEmbedding
from tests.conftest import make_detection, make_file

# The script imports its sibling `observation_sort` by bare name. Make
# that sibling importable when the script's functions are called here.
_INFERENCE_DIR = Path(__file__).resolve().parents[2] / "app" / "ml" / "inference"
sys.path.insert(0, str(_INFERENCE_DIR))


@pytest.fixture
def sort_db(tmp_path):
    """A file-based SQLite DB with the full schema and a bound session.

    File-based (not the shared in-memory test engine) because the sort
    helpers open the DB by path in read-only mode. Plain rollback journal
    (no WAL) so a committed write is visible to that read-only handle.
    """
    path = tmp_path / "sort.db"
    engine = create_engine(f"sqlite:///{path}")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    try:
        yield str(path), session
    finally:
        session.close()
        engine.dispose()


class NumpyFlatIP:
    """Exact inner-product index, the same contract as faiss.IndexFlatIP."""

    def __init__(self, dim: int):
        self._dim = dim
        self._vectors = np.empty((0, dim), dtype=np.float32)

    def add(self, vectors) -> None:
        self._vectors = np.vstack([self._vectors, np.asarray(vectors)])

    def search(self, queries, k):
        queries = np.atleast_2d(np.asarray(queries))
        sims = queries @ self._vectors.T
        # Descending by similarity, ties broken by index, exactly how a
        # flat index enumerates equal-scoring vectors.
        idxs = np.argsort(-sims, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(sims, idxs, axis=1), idxs


@pytest.fixture
def fake_faiss(monkeypatch):
    """Put a numpy-backed `faiss` in sys.modules for the script's local import.

    FAISS is not installed in the backend venv. `IndexFlatIP` is exact
    brute-force inner product, which numpy reproduces exactly at test
    sizes, so the stand-in changes nothing about what is under test.
    """
    module = types.ModuleType("faiss")
    module.IndexFlatIP = NumpyFlatIP
    monkeypatch.setitem(sys.modules, "faiss", module)
    return module


UNIT_VECTOR = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def embedded_detection(
    session,
    deployment_id: str,
    *,
    label: str,
    captured_at: datetime,
    vector: np.ndarray = UNIT_VECTOR,
    verified: bool = False,
):
    """One file + detection carrying `label`, with a four-dimensional embedding.

    By default every detection gets the same unit vector, so each one's
    nearest neighbours are simply everything else. A test that needs an
    order passes its own unit-length vectors.
    """
    f = make_file(
        session,
        deployment_id=deployment_id,
        captured_at_local=captured_at,
        width_px=1920,
        height_px=1080,
    )
    d = make_detection(
        session, file_id=f.id, confidence=0.9, label=label, verified=verified
    )
    session.add(
        DetectionEmbedding(
            id=str(uuid.uuid4()),
            detection_id=d.id,
            embedding_model_id="DINOV2-VITB14",
            vector=vector.astype(np.float16).tobytes(),
            dimension=4,
            l2_norm=1.0,
        )
    )
    session.flush()
    return d
