"""Find similar: what ``do_search`` returns for one example crop.

The view shows unverified crops, most similar first, and takes acted
crops out as they become verified. These tests pin the parts of that the
script owns: the order, the pool the filters select, the two counts that
say whether the cap bit, and the example itself, which is a card in the
grid and is often not in the pool it is compared with.
"""

import math
from datetime import datetime

import numpy as np
import pytest

from app.ml.inference import similarity_script
from app.ml.inference.similarity_script import do_search
from tests.conftest import make_deployment, make_detection, make_file, make_project
from tests.ml.conftest import embedded_detection


def _at_angle(degrees: float) -> np.ndarray:
    """A unit vector that far from the example's, so a wider angle is less similar."""
    rad = math.radians(degrees)
    return np.array([math.cos(rad), math.sin(rad), 0.0, 0.0], dtype=np.float32)


def _crop(session, deployment_id, *, degrees: float, day: int, **kw):
    return embedded_detection(
        session,
        deployment_id,
        label="stump",
        captured_at=datetime(2024, 1, day, 12),
        vector=_at_angle(degrees),
        **kw,
    )


@pytest.fixture
def project(sort_db):
    db_path, s = sort_db
    p = make_project(s)
    dep = make_deployment(s, project_id=p.id)
    return db_path, s, p, dep


def test_results_come_most_similar_first_without_the_example(project, fake_faiss):
    db_path, s, p, dep = project
    example = _crop(s, dep.id, degrees=0, day=1)
    far = _crop(s, dep.id, degrees=60, day=2)
    near = _crop(s, dep.id, degrees=10, day=3)
    middle = _crop(s, dep.id, degrees=30, day=4)
    s.commit()

    result = do_search(
        db_path, p.id, {"anchor_detection_id": example.id, "filters": {}}
    )

    assert result["anchor"]["detection_id"] == example.id
    assert [d["detection_id"] for d in result["results"]] == [
        near.id, middle.id, far.id,
    ]
    sims = [d["similarity"] for d in result["results"]]
    assert sims == sorted(sims, reverse=True)
    assert result["total_results"] == 3


def test_limit_keeps_the_most_similar(project, fake_faiss):
    db_path, s, p, dep = project
    example = _crop(s, dep.id, degrees=0, day=1)
    _crop(s, dep.id, degrees=60, day=2)
    near = _crop(s, dep.id, degrees=10, day=3)
    s.commit()

    result = do_search(
        db_path, p.id,
        {"anchor_detection_id": example.id, "filters": {}, "limit": 1},
    )

    assert [d["detection_id"] for d in result["results"]] == [near.id]


def test_unverified_filter_keeps_verified_crops_out(project, fake_faiss):
    """The view's own selection: a crop that got its verdict leaves."""
    db_path, s, p, dep = project
    example = _crop(s, dep.id, degrees=0, day=1)
    _crop(s, dep.id, degrees=10, day=2, verified=True)
    open_one = _crop(s, dep.id, degrees=30, day=3)
    s.commit()

    result = do_search(
        db_path, p.id,
        {"anchor_detection_id": example.id, "filters": {"verified": False}},
    )

    assert [d["detection_id"] for d in result["results"]] == [open_one.id]
    assert result["total_loaded"] == 2  # the example and the open crop
    assert result["total_matching"] == 2


def test_a_verified_example_outside_the_pool_is_still_the_example(
    project, fake_faiss
):
    """Unverified-only pool, verified example: the common case once the
    user has judged the example. It is read on its own, through the query
    every card is read through, so it carries the card fields."""
    db_path, s, p, dep = project
    example = _crop(s, dep.id, degrees=0, day=1, verified=True)
    near = _crop(s, dep.id, degrees=10, day=2)
    s.commit()

    result = do_search(
        db_path, p.id,
        {"anchor_detection_id": example.id, "filters": {"verified": False}},
    )

    anchor = result["anchor"]
    assert anchor["detection_id"] == example.id
    assert anchor["verified"] is True
    # Fields the hand-written anchor query used to leave out.
    for field in ("label_taxonomy_id", "frame_number", "track_id", "track_frames"):
        assert field in anchor
    assert anchor["label_taxonomy_id"] == example.label_taxonomy_id
    assert [d["detection_id"] for d in result["results"]] == [near.id]


def test_counts_say_when_the_cap_bit(project, fake_faiss, monkeypatch):
    """The pool is the newest crops up to the budget. Older ones are not
    searched, and the two counts are how the view can say so."""
    db_path, s, p, dep = project
    monkeypatch.setattr(similarity_script, "MAX_SUGGESTION_EMBEDDINGS", 3)
    oldest = _crop(s, dep.id, degrees=5, day=1)
    for day in (2, 3):
        _crop(s, dep.id, degrees=20 * day, day=day)
    example = _crop(s, dep.id, degrees=0, day=4)
    s.commit()

    result = do_search(
        db_path, p.id, {"anchor_detection_id": example.id, "filters": {}}
    )

    assert result["total_loaded"] == 3
    assert result["total_matching"] == 4
    # The most similar crop is the oldest, and the cap left it out.
    assert oldest.id not in [d["detection_id"] for d in result["results"]]


def test_search_does_not_read_the_walk_budget(project, fake_faiss, monkeypatch):
    """A search has no walk, so the small walk budget must not cap it."""
    db_path, s, p, dep = project
    monkeypatch.setattr(similarity_script, "MAX_EMBEDDINGS", 2)
    example = _crop(s, dep.id, degrees=0, day=1)
    for day in (2, 3, 4):
        _crop(s, dep.id, degrees=10 * day, day=day)
    s.commit()

    result = do_search(
        db_path, p.id, {"anchor_detection_id": example.id, "filters": {}}
    )

    assert result["total_loaded"] == result["total_matching"] == 4


def test_empty_pool_still_answers_with_counts(project, fake_faiss):
    """Every other crop is verified: nothing to show, and the answer keeps
    its shape."""
    db_path, s, p, dep = project
    example = _crop(s, dep.id, degrees=0, day=1, verified=True)
    s.commit()

    result = do_search(
        db_path, p.id,
        {"anchor_detection_id": example.id, "filters": {"verified": False}},
    )

    assert result["results"] == []
    assert result["total_results"] == 0
    assert result["total_loaded"] == 0
    assert result["total_matching"] == 0


def test_an_example_without_an_embedding_says_so(project, fake_faiss):
    """The default sort lists crops that were never embedded, such as a
    box drawn by hand, so this message reaches the user."""
    db_path, s, p, dep = project
    f = make_file(s, deployment_id=dep.id, captured_at_local=datetime(2024, 1, 1))
    drawn = make_detection(s, file_id=f.id, label="stump")
    _crop(s, dep.id, degrees=0, day=2)
    s.commit()

    with pytest.raises(ValueError, match="has no embedding"):
        do_search(db_path, p.id, {"anchor_detection_id": drawn.id, "filters": {}})


def test_an_example_from_another_project_is_not_found(project, fake_faiss):
    """The example is read inside the project, like every card."""
    db_path, s, p, dep = project
    other = make_project(s)
    other_dep = make_deployment(s, project_id=other.id)
    foreign = _crop(s, other_dep.id, degrees=0, day=1)
    _crop(s, dep.id, degrees=0, day=2)
    s.commit()

    with pytest.raises(ValueError, match="has no embedding"):
        do_search(db_path, p.id, {"anchor_detection_id": foreign.id, "filters": {}})
