"""The similarity order: the walk reads a neighbour table looked up in batches.

``_greedy_walk`` chains crops so that neighbours in the order look alike:
start at the densest one, then always step to the most similar crop not
yet placed. It used to run one search per step. Every crop's nearest
neighbours are now looked up first, in batches (``_nearest_neighbors``),
and the walk reads that table. ``_greedy_order`` is the two together.

That is a change of speed only, and these tests hold it to that: the
order must be exactly what the one-search-per-step walk gave. The old
walk is kept below as the reference, written out as plainly as possible.
The speed itself was measured on real data (see "The similarity order"
in DEVELOPERS.md); a unit test on a few hundred vectors cannot show it.
"""

import numpy as np
import pytest

from app.ml.inference import similarity_script
from app.ml.inference.similarity_script import (
    WALK_NEIGHBORS,
    _greedy_order,
    _greedy_walk,
    _nearest_neighbors,
)
from tests.ml.conftest import NumpyFlatIP

# Every test here calls the script's neighbour lookup, which imports FAISS.
pytestmark = pytest.mark.usefixtures("fake_faiss")

DIM = 8


def _index(vectors: np.ndarray) -> NumpyFlatIP:
    index = NumpyFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def _clusters(n_clusters: int, per_cluster: int, spread: float = 0.05, seed: int = 0):
    """Shuffled unit vectors in clusters, and the cluster of each."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_clusters, DIM))
    cluster = np.repeat(np.arange(n_clusters), per_cluster)
    vectors = centres[cluster] + rng.normal(0, spread, (len(cluster), DIM))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    shuffle = rng.permutation(len(cluster))
    return vectors[shuffle].astype(np.float32), cluster[shuffle]


def _one_search_per_step(vectors: np.ndarray) -> list[int]:
    """The walk as it was: the reference the batched walk must match."""
    n = len(vectors)
    index = _index(vectors)
    similarities, _ = index.search(vectors, min(11, n))
    current = int(similarities[:, 1:].sum(axis=1).argmax())
    visited = np.zeros(n, dtype=bool)
    order = []
    for _ in range(n):
        order.append(current)
        visited[current] = True
        if len(order) == n:
            break
        _, ranked = index.search(vectors[current], n)
        current = next(int(i) for i in ranked[0] if not visited[i])
    return order


@pytest.mark.parametrize(
    ("n_clusters", "per_cluster"),
    [
        (1, 1),      # a single crop
        (1, 2),      # two
        (3, 5),      # fewer crops than neighbours looked up
        (4, 16),     # exactly as many
        (5, 40),     # more: neighbours run out and the walk must look further
        (12, 60),    # many clusters, many dead ends
    ],
)
def test_the_order_is_what_one_search_per_step_gave(n_clusters, per_cluster):
    vectors, _ = _clusters(n_clusters, per_cluster)

    assert _greedy_order(vectors) == _one_search_per_step(vectors)


def test_the_order_holds_when_neighbours_run_out_often(monkeypatch):
    """With eleven neighbours looked up (the fewest the seed needs: itself
    and ten), a walk through clusters of thirty keeps running out and
    falls back to comparing a crop with all the others. Same order still."""
    monkeypatch.setattr(similarity_script, "WALK_NEIGHBORS", 11)
    vectors, _ = _clusters(6, 30)

    assert _greedy_order(vectors) == _one_search_per_step(vectors)


def test_the_order_holds_across_search_batches(monkeypatch):
    """The lookups are chunked for the progress bar; chunking changes nothing."""
    monkeypatch.setattr(similarity_script, "NEIGHBOR_SEARCH_CHUNK", 7)
    vectors, _ = _clusters(6, 30)

    assert _greedy_order(vectors) == _one_search_per_step(vectors)


def test_identical_crops_keep_the_order():
    """Burst photos give identical vectors, so ties are common.

    Compared by vector, not by index: which of two identical crops comes
    first is a tie that the last bit of a float decides, and that differs
    between processors. It failed one CI run in three."""
    vectors, _ = _clusters(4, 10)
    doubled = np.vstack([vectors, vectors])

    order = _greedy_order(doubled)

    assert sorted(order) == list(range(len(doubled)))
    np.testing.assert_array_equal(
        doubled[order], doubled[_one_search_per_step(doubled)]
    )


def test_tight_clusters_come_out_whole():
    vectors, cluster = _clusters(6, 50, spread=0.01)

    order = _greedy_order(vectors)

    walked = cluster[order]
    assert 1 + int(np.sum(walked[1:] != walked[:-1])) == 6


def test_no_crops_no_order():
    vectors = np.empty((0, DIM), dtype=np.float32)

    assert _greedy_order(vectors) == []


def test_progress_runs_from_zero_to_the_total(monkeypatch):
    vectors, _ = _clusters(6, 100)
    events = []
    monkeypatch.setattr(
        similarity_script, "_emit_progress", lambda *event: events.append(event)
    )

    table = _nearest_neighbors(vectors, WALK_NEIGHBORS)
    _greedy_walk(vectors, *table, progress_phase="sort")

    assert events[0] == ("sort", 0, 600)
    assert events[-1] == ("sort", 600, 600)
    done = [event[1] for event in events]
    assert done == sorted(done)


def test_no_progress_unless_asked(monkeypatch):
    """The sequence sort walks its representatives without a phase."""
    vectors, _ = _clusters(6, 100)
    events = []
    monkeypatch.setattr(
        similarity_script, "_emit_progress", lambda *event: events.append(event)
    )

    _greedy_order(vectors)

    assert events == []


def test_the_sort_reads_fifty_thousand():
    """As many crops as the sequence sort already sends to the grid."""
    assert similarity_script.MAX_EMBEDDINGS == 50_000
    assert similarity_script.MAX_EMBEDDINGS == similarity_script.MAX_DETECTIONS
