"""
Standalone similarity script — runs as subprocess in env-addaxai-base.

Performs greedy nearest-neighbor similarity sort or FAISS nearest-neighbor
search on detection embeddings stored in a SQLite database. No app imports
— uses only stdlib plus numpy and faiss-cpu.

Usage:
    python similarity_script.py \
        --db-path /path/to/addaxai.db \
        --project-id <uuid> \
        --operation sort \
        --params '{"filters": {...}}'

Output: NDJSON event stream on stdout. Each line is one of:
    {"type": "progress", "phase": "load|sort|neighbors", "done": N, "total": M}
    {"type": "result", "detections": [...], "total_detections": N,
     "total_loaded": N, "total_matching": N}
    {"type": "error", "message": "..."}

Exit code: 0 on success (with a "result" line), non-zero on unhandled
errors (an "error" line is still emitted before exit). Streaming via
NDJSON keeps progress reporting on a single channel; the parent service
just relays lines to the HTTP client.

Following CONVENTIONS.md: crash early and loudly, no silent failures.
"""

import argparse
import json
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np

# Three independent limits (see the load paths):
#   MAX_EMBEDDINGS: the walk budget. The similarity sort chains its crops
#     with `_greedy_walk`, whose cost grows with the square of the pool:
#     about 5 s at 20k and 34 s at 48k (DINOv2 ViT-L, M-series Mac). Also
#     caps the sequence representatives. Every crop loaded is sent to the
#     grid as well, the same payload `MAX_DETECTIONS` allows.
#   MAX_SUGGESTION_EMBEDDINGS: the budget where nothing walks: the neighbour
#     vote of the suggestions sort and the cohorts badge, and the find-similar
#     search. One batched search (about 5 s at 100k), so it can be five times
#     larger. Peak memory is about 0.5 GB.
#   MAX_DETECTIONS: the payload/grid budget, the most detections returned
#     to (and rendered by) the frontend by the sequence sort. No FAISS cost.
MAX_EMBEDDINGS = 50_000
MAX_SUGGESTION_EMBEDDINGS = 100_000
MAX_DETECTIONS = 50_000

# How many nearest neighbours the walk looks up per crop. A step takes the
# nearest one not yet placed; when all of them are placed it compares the
# crop with every other one instead (about 1 step in 15).
WALK_NEIGHBORS = 64

# How many nearest neighbours vote on a crop's label, the crop itself
# aside: the "x of 10 similar crops share this label" meter and the
# suggestions both come from this vote.
VOTE_NEIGHBORS = 10

# Rows per batched neighbour search. Chunking gives identical results (the
# index is exact) and lets the progress bar move during the search.
NEIGHBOR_SEARCH_CHUNK = 2_000

# How often to emit progress events during long loops. Tuned for ~50ms
# between updates at typical scales: 500 rows per SQL emission, 200
# steps per O(n) loop. Smaller intervals would flood the wire; larger
# would make the bar feel stuck.
PROGRESS_LOAD_EVERY = 500
PROGRESS_LOOP_EVERY = 200

# Minimum share of usable neighbours that must carry the candidate
# label before we surface it as a suggestion. Without this, a plurality
# of 3/10 wins and produces noisy suggestions; 0.6 means a clear
# majority is required. Tunable, start point set from beta feedback.
NEIGHBOR_MAJORITY_FRACTION = 0.6


def _emit_event(event: dict[str, Any]) -> None:
    """Write one NDJSON line to stdout. Flushed so the parent sees it live."""
    sys.stdout.write(json.dumps(event, default=str) + "\n")
    sys.stdout.flush()


def _emit_progress(phase: str, done: int, total: int) -> None:
    _emit_event({"type": "progress", "phase": phase, "done": done, "total": total})

# ── SQL ──────────────────────────────────────────────────────────────────

# Detection + file + sequence columns shared by both load paths. `d.id AS
# detection_id` equals the embedding table's detection_id via the join,
# so the two queries return the same column set (the embedding path just
# adds the vector). Selecting the same columns lets `_row_to_meta` and
# `_build_query` serve both without branching.
_DETECTION_COLUMNS = """
       d.id AS detection_id,
       d.label, d.label_taxonomy_id, d.label_confidence, d.scientific_name,
       d.common_name,
       d.confidence, d.category,
       d.verified, d.suggestion_dismissed,
       d.classification_method, d.file_id, d.frame_number,
       d.bbox_x, d.bbox_y, d.bbox_width, d.bbox_height,
       d.track_id,
       -- How many frames the tracker followed this animal for. Drives the
       -- badge that opens a track on the Detections tab. Correlated, like
       -- the sequence columns: strictly one row per detection.
       (SELECT t2.frame_count FROM tracks t2 WHERE t2.id = d.track_id)
           AS track_frames,
       f.deployment_id, f.captured_at_local, f.width_px, f.height_px,
       f.flagged AS file_flagged, f.favorited AS file_favorited,
       s.name AS site_name,
       -- Sequence membership for the "By sequence" sort and sequence dividers.
       -- sequence_files is many-to-many in the schema but one-sequence-per-file
       -- in practice (clustering deletes+recreates a deployment's sequences,
       -- assigning each file once). Correlated subqueries keep the result
       -- strictly one row per detection, which the greedy walk and counts
       -- depend on; a LEFT JOIN could multiply rows if that invariant ever
       -- broke. Indexed by idx_sequence_files_file.
       (SELECT ef.sequence_id FROM sequence_files ef WHERE ef.file_id = f.id LIMIT 1)
           AS sequence_id,
       (SELECT ef.position FROM sequence_files ef WHERE ef.file_id = f.id LIMIT 1)
           AS sequence_position,
       (SELECT e.sequence_start_local FROM sequence_files ef
        JOIN sequences e ON e.id = ef.sequence_id
        WHERE ef.file_id = f.id LIMIT 1) AS sequence_start_local"""

# File / deployment / site joins + the project scope, shared by all three
# queries. Ends on a WHERE clause so `_build_query` can append " AND ..."
# filter clauses.
#
# The video gate is part of the scope, not a user-facing filter. A video's
# detections sit on every sampled frame, and all boxes of one track are the
# same animal, so only the box on the track's representative frame is a
# card: the one the tracking script kept a crop of. The other boxes stay in
# the database and draw in the video player. No exception for verified
# boxes: a verdict on the card reaches every box of its track, so letting
# those through would turn each frame of a verified track into a card.
# This is `on_visible_frame` (`ml/detection_visibility.py`) written as SQL,
# because this script runs outside the app and cannot import it.
#
# Images are never gated. This mirrors `on_embeddable_surface` in
# routers/labels.py, `build_embedding_input`, the annotated exports and
# `shouldDrawBbox` on the frontend.
_SCOPE = """
WHERE dep.project_id = ?
  AND (f.file_type != 'video'
       OR EXISTS (SELECT 1 FROM tracks t
                  WHERE t.id = d.track_id
                    AND t.representative_frame_number = d.frame_number))"""

_COMMON_JOINS = f"""
JOIN files f ON f.id = d.file_id
JOIN deployments dep ON dep.id = f.deployment_id
LEFT JOIN sites s ON s.id = dep.site_id{_SCOPE}"""

# Similarity / suggestions path: needs the embedding vector, so the base
# table is detection_embeddings (only embedded detections appear).
BASE_SQL = f"""
SELECT de.vector, de.l2_norm,
{_DETECTION_COLUMNS}
FROM detection_embeddings de
JOIN detections d ON d.id = de.detection_id
{_COMMON_JOINS}
"""

# Metadata-only path (sequence / time sorts): no embedding needed, so the
# base table is detections. Every detection passing the filters is
# included, embedded or not.
METADATA_SQL = f"""
SELECT
{_DETECTION_COLUMNS}
FROM detections d
{_COMMON_JOINS}
"""

# The label filter tree's counts: boxes per label under every other
# filter, from the grid's own scope and clauses, so the number beside a
# label is what ticking that label alone would show. Run by the backend
# (``label_service.count_detections_by_label``), not by this script; the
# caller appends the GROUP BY after ``_build_query``'s AND clauses.
#
# The join order is fixed with CROSS JOIN, project first, which SQLite
# documents for exactly this. Left to itself, SQLite 3.45 walked every box
# of the whole database in label order to save the GROUP BY sort, once a
# Verified filter was set: 29 s for a 27K-photo project next to a 900K one.
# Project first is safe here because this count never carries a label
# filter. The grid's own queries do, and there the right start depends on
# how many boxes the label has, so they keep SQLite's choice.
COUNT_BY_LABEL_SQL = f"""
SELECT d.label_taxonomy_id AS label_taxonomy_id, COUNT(*) AS n
FROM deployments dep
CROSS JOIN files f ON f.deployment_id = dep.id
CROSS JOIN detections d ON d.file_id = f.id
LEFT JOIN sites s ON s.id = dep.site_id{_SCOPE}
"""

# Which filtered detections have an embedding — ids only, no vectors. Used
# by "Sort by sequence" to pick one representative per sequence without loading
# every embedded vector.
PRESENCE_SQL = f"""
SELECT de.detection_id AS detection_id
FROM detection_embeddings de
JOIN detections d ON d.id = de.detection_id
{_COMMON_JOINS}
"""

def _build_query(
    project_id: str, filters: dict, base_sql: str = BASE_SQL
) -> tuple[str, list]:
    """Build filtered SQL query from filter dict. Returns (sql, params).

    ``base_sql`` is the SELECT ending on ``WHERE dep.project_id = ?``;
    the filter clauses are appended with AND. Defaults to the embedding
    query (``BASE_SQL``); the metadata sort path passes ``METADATA_SQL``.
    The filter clauses only reference ``d.`` / ``f.`` / ``dep.`` columns,
    so they are valid against both bases.
    """
    clauses: list[str] = []
    params: list = [project_id]

    if filters.get("labels"):
        placeholders = ",".join("?" for _ in filters["labels"])
        clauses.append(f"d.label_taxonomy_id IN ({placeholders})")
        params.extend(filters["labels"])

    if filters.get("site_ids"):
        # "null" is the reserved NO_SITE_SENTINEL token for deployments
        # with site_id IS NULL. Translate into the equivalent SQL and
        # handle mixed (sentinel + real site IDs) correctly.
        site_ids = list(filters["site_ids"])
        include_null = "null" in site_ids
        real_ids = [s for s in site_ids if s != "null"]
        if include_null and real_ids:
            placeholders = ",".join("?" for _ in real_ids)
            clauses.append(f"(dep.site_id IS NULL OR dep.site_id IN ({placeholders}))")
            params.extend(real_ids)
        elif include_null:
            clauses.append("dep.site_id IS NULL")
        elif real_ids:
            placeholders = ",".join("?" for _ in real_ids)
            clauses.append(f"dep.site_id IN ({placeholders})")
            params.extend(real_ids)

    if filters.get("date_from"):
        clauses.append("f.captured_at_local >= ?")
        params.append(filters["date_from"])

    if filters.get("date_to"):
        clauses.append("f.captured_at_local <= ?")
        params.append(filters["date_to"])

    # `project_floor` is the project's counting_threshold and applies the
    # global scope rule: pass on confidence, or verified as something
    # real. Hand-written copy of `threshold_or_verified` and its
    # NON_LABEL_CLASSES in `app/ml/label_exclusion.py` (this script runs
    # with no `app.*` on its path) — keep the three lists in step. The
    # label clause is what keeps a verified file's rejected weak boxes
    # ("false detection" below the floor) out of the grid. `min_confidence`
    # is the user's slider and is applied LITERALLY — a verified
    # low-confidence detection passes the floor's OR clause but cannot
    # satisfy a narrow user-set min.
    if filters.get("project_floor") is not None:
        clauses.append(
            "(d.confidence >= ? OR (d.verified = 1 AND (d.label IS NULL"
            " OR lower(d.label) NOT IN"
            " ('bait','blank','empty','false detection','non-animal','none','vide'))))"
        )
        params.append(filters["project_floor"])

    if filters.get("min_confidence") is not None:
        clauses.append("d.confidence >= ?")
        params.append(filters["min_confidence"])

    if filters.get("max_confidence") is not None:
        clauses.append("d.confidence <= ?")
        params.append(filters["max_confidence"])

    # Hand-written copy of `classification_score_in_range` in
    # app/ml/label_exclusion.py (no app.* imports here): the range is a
    # filter on classified boxes only, so an unclassified box (NULL
    # score) passes it. A bare `>=` would reject it, since SQLite treats
    # `NULL >= 0.0` as NULL. Keep the two in step.
    if filters.get("min_label_confidence") is not None:
        clauses.append("(d.label_confidence IS NULL OR d.label_confidence >= ?)")
        params.append(filters["min_label_confidence"])

    if filters.get("max_label_confidence") is not None:
        clauses.append("(d.label_confidence IS NULL OR d.label_confidence <= ?)")
        params.append(filters["max_label_confidence"])

    if filters.get("category"):
        clauses.append("d.category = ?")
        params.append(filters["category"])

    if filters.get("verified") is not None:
        clauses.append("d.verified = ?")
        params.append(1 if filters["verified"] else 0)

    # File-level triage marks (the Counts filters on Labels). Absent
    # means "all"; the values mirror the sequences endpoint's.
    if filters.get("flagged"):
        clauses.append("f.flagged = ?")
        params.append(1 if filters["flagged"] == "flagged" else 0)

    if filters.get("favorited"):
        clauses.append("f.favorited = ?")
        params.append(1 if filters["favorited"] == "favorited" else 0)

    sql = base_sql
    if clauses:
        sql += " AND " + " AND ".join(clauses)

    return sql, params


def _row_to_meta(row: sqlite3.Row) -> dict:
    """Build the per-detection metadata dict shared by both load paths.

    Reads only detection / file / sequence columns (no embedding fields),
    so it works for rows from either ``BASE_SQL`` or ``METADATA_SQL``.
    """
    ts = row["captured_at_local"]
    if ts and not isinstance(ts, str):
        ts = str(ts)

    sequence_start = row["sequence_start_local"]
    if sequence_start and not isinstance(sequence_start, str):
        sequence_start = str(sequence_start)

    return {
        # frame_number, track_id and track_frames must be copied here as
        # well as selected above. frame_number was selected and dropped
        # for months, so it read as null on the wire the whole time; the
        # round trip is pinned by tests/ml/test_similarity_summary_fields.
        "frame_number": row["frame_number"],
        "track_id": row["track_id"],
        "track_frames": row["track_frames"],
        "label": row["label"],
        "label_taxonomy_id": row["label_taxonomy_id"],
        "label_confidence": row["label_confidence"],
        "scientific_name": row["scientific_name"],
        "common_name": row["common_name"],
        "confidence": row["confidence"],
        "category": row["category"],
        "verified": bool(row["verified"]),
        "suggestion_dismissed": bool(row["suggestion_dismissed"]),
        "classification_method": row["classification_method"],
        "file_id": row["file_id"],
        "file_flagged": bool(row["file_flagged"]),
        "file_favorited": bool(row["file_favorited"]),
        "deployment_id": row["deployment_id"],
        "captured_at_local": ts,
        "site_name": row["site_name"],
        "sequence_id": row["sequence_id"],
        "sequence_position": row["sequence_position"],
        "sequence_start_local": sequence_start,
        "bbox_x": row["bbox_x"],
        "bbox_y": row["bbox_y"],
        "bbox_width": row["bbox_width"],
        "bbox_height": row["bbox_height"],
        "width_px": row["width_px"],
        "height_px": row["height_px"],
    }


def _load_metadata(
    db_path: str, project_id: str, filters: dict,
    max_detections: int = MAX_DETECTIONS,
) -> tuple[list[str], list[dict], int]:
    """Load detections for the metadata sorts, returning (ids, metas, total).

    Same filters and ``project_floor`` as the embedding path, but reads
    ``FROM detections`` so detections without an embedding are included.
    No vectors, no FAISS. Emits ``"detections"`` load progress: this is the
    dominant cost of the sequence / time sorts now that the cap is up to 50k
    rows, so it drives a real progress bar instead of a spinner.

    Capped to the newest ``max_detections`` by capture time (a memory
    guard); the caller reorders this subset. ``total`` is the uncapped
    count of the matching pool, so callers can tell the user when the
    result was capped. Dateless detections sort last, so they are the
    first dropped when capping.
    """
    sql, params = _build_query(project_id, filters, METADATA_SQL)

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        count_sql = f"SELECT COUNT(*) FROM ({sql})"
        total = conn.execute(count_sql, params).fetchone()[0] or 0
        if total == 0:
            return [], [], 0

        loaded = min(total, max_detections)
        load_sql = f"{sql} ORDER BY f.captured_at_local DESC LIMIT ?"
        _emit_progress("detections", 0, loaded)
        detection_ids: list[str] = []
        metas: list[dict] = []
        for i, row in enumerate(conn.execute(load_sql, [*params, max_detections])):
            detection_ids.append(row["detection_id"])
            metas.append(_row_to_meta(row))
            if (i + 1) % PROGRESS_LOAD_EVERY == 0:
                _emit_progress("detections", i + 1, loaded)
        _emit_progress("detections", loaded, loaded)
        return detection_ids, metas, total
    finally:
        conn.close()


def _load_embeddings(
    db_path: str, project_id: str, filters: dict, max_embeddings: int = MAX_EMBEDDINGS
) -> tuple[np.ndarray, list[str], list[dict], int]:
    """Load embeddings from SQLite, returning (vectors, ids, metadata, total).

    Streams the result set so the caller can report progress. Capped to
    the newest ``max_embeddings`` by capture time (the FAISS budget; the
    greedy walk holds every vector in RAM). ``total`` is the uncapped
    count of the matching pool so callers can tell the user when the
    result was capped.
    """
    sql, params = _build_query(project_id, filters)

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        # COUNT(*) on a wrapped subquery: clean and dialect-portable, and
        # SQLite plans it cheaply because the planner can short-circuit
        # the SELECT list. Gives both the progress size and the uncapped
        # total returned to the caller.
        count_sql = f"SELECT COUNT(*) FROM ({sql})"
        total = conn.execute(count_sql, params).fetchone()[0] or 0

        if total == 0:
            return np.empty((0, 0), dtype=np.float32), [], [], 0

        # Load only the newest cap by capture time (dateless rows last).
        loaded = min(total, max_embeddings)
        load_sql = f"{sql} ORDER BY f.captured_at_local DESC LIMIT ?"

        _emit_progress("load", 0, loaded)

        cursor = conn.execute(load_sql, [*params, max_embeddings])
        vectors: list[np.ndarray] = []
        detection_ids: list[str] = []
        metadata_list: list[dict] = []

        for i, row in enumerate(cursor):
            vec = np.frombuffer(row["vector"], dtype=np.float16).astype(np.float32)
            l2_norm = row["l2_norm"]
            if l2_norm and l2_norm > 0:
                vec = vec / l2_norm
            vectors.append(vec)
            detection_ids.append(row["detection_id"])
            metadata_list.append(_row_to_meta(row))

            if (i + 1) % PROGRESS_LOAD_EVERY == 0:
                _emit_progress("load", i + 1, loaded)

        _emit_progress("load", loaded, loaded)
    finally:
        conn.close()

    vectors_f32 = np.stack(vectors)
    return vectors_f32, detection_ids, metadata_list, total


def _load_embedding_presence(
    db_path: str, project_id: str, filters: dict
) -> set[str]:
    """Detection ids (matching the filters) that have an embedding.

    Ids only, no vectors, so it stays cheap even for a large pool. Lets
    the sequence sort pick each sequence's representative crop without loading
    every embedded vector.
    """
    sql, params = _build_query(project_id, filters, PRESENCE_SQL)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return {row["detection_id"] for row in conn.execute(sql, params)}
    finally:
        conn.close()


def _load_vectors_by_id(
    db_path: str, detection_ids: list[str]
) -> dict[str, np.ndarray]:
    """Load unit-normalised vectors for specific detection ids only.

    Chunked to respect SQLite's bound-variable limit. Used to fetch just
    the sequence representatives (one per sequence) rather than every vector.
    """
    if not detection_ids:
        return {}
    out: dict[str, np.ndarray] = {}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        for start in range(0, len(detection_ids), 900):
            chunk = detection_ids[start : start + 900]
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                "SELECT detection_id, vector, l2_norm FROM detection_embeddings "
                f"WHERE detection_id IN ({placeholders})",
                chunk,
            )
            for row in rows:
                vec = np.frombuffer(
                    row["vector"], dtype=np.float16
                ).astype(np.float32)
                l2_norm = row["l2_norm"]
                if l2_norm and l2_norm > 0:
                    vec = vec / l2_norm
                out[row["detection_id"]] = vec
    finally:
        conn.close()
    return out


# Ordering of Linnaean ranks used by the descendant filter. A row with
# `level == "class"` sits at index 0 (broadest); `variant` (one rank
# below species) at 5. label_taxonomy stores levels exactly as these keys.
_TAXON_RANK_INDEX: dict[str, int] = {
    "class": 0,
    "order": 1,
    "family": 2,
    "genus": 3,
    "species": 4,
    "variant": 5,
}


def _load_label_taxonomy(
    db_path: str, project_id: str, label_list: list[str | None]
) -> dict[str, dict]:
    """Return {label_name: {level, taxon_class, ...}} for the labels in use.

    Scopes the lookup to the project's classification model so two
    models that share a label name cannot collide. Custom labels
    (per-project rows) are picked up alongside the model's taxonomy.
    """
    unique_labels = sorted({lab for lab in label_list if lab})
    if not unique_labels:
        return {}

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        # Match the model the project uses, plus this project's own
        # custom labels (which carry project_id and a NULL or matching
        # classification_model_id). A row with the same name but a
        # different model is ignored.
        cls_model_row = conn.execute(
            "SELECT classification_model_id FROM projects WHERE id = ?",
            (project_id,),
        ).fetchone()
        cls_model = cls_model_row[0] if cls_model_row else None

        placeholders = ",".join("?" for _ in unique_labels)
        params: list = list(unique_labels)
        where = f"name IN ({placeholders})"
        if cls_model is not None:
            where += " AND (classification_model_id = ? OR project_id = ?)"
            params.extend([cls_model, project_id])

        rows = conn.execute(
            f"""
            SELECT name, level, taxon_class, taxon_order, taxon_family,
                   taxon_genus, taxon_species
            FROM label_taxonomy
            WHERE {where}
            """,
            params,
        ).fetchall()
    finally:
        conn.close()

    return {r["name"]: dict(r) for r in rows}


def _is_useful_suggestion(
    suggested: dict | None, current: dict | None
) -> bool:
    """Decide whether to surface a neighbour-majority label as a suggestion.

    Keeps:
    - More specific (descendant) suggestions: e.g. canis → domestic dog.
    - Same-rank (lateral) suggestions: e.g. grey fox → coyote, mule deer
      → white-tailed deer. This is the dominant model-error mode for
      visually similar sibling species and is the case the user most
      often needs to fix.

    Drops:
    - Broader-rank (ancestor) suggestions: e.g. grey fox → mammals,
      domestic dog → canis. Going to a broader rank loses information
      and is almost never the right correction in a verification flow.
    - Anything where either side has no usable Linnaean rank
      (labels like "false detection" or custom labels without a
      taxonomy row). Without a rank we cannot compare safely.
    """
    if not suggested or not current:
        return False
    s_rank = _TAXON_RANK_INDEX.get(suggested.get("level") or "")
    c_rank = _TAXON_RANK_INDEX.get(current.get("level") or "")
    if s_rank is None or c_rank is None:
        return False
    return s_rank >= c_rank


def _compute_crop_bbox(meta: dict) -> dict | None:
    """Where the box sits inside its crop, for the card's overlay.

    One line, because the geometry lives in ``crop_box.bbox_within_crop``
    beside the crop it describes; the track endpoint answers with the
    same function.

    Imported here, not at the top: `crop_box` is a sibling file, found by
    name because the script runs by path. The backend also imports this
    module in-process (the label tree's counts), where the sibling is not
    on the path; it never computes a crop there.
    """
    from crop_box import bbox_within_crop

    return bbox_within_crop(
        meta["bbox_width"], meta["bbox_height"],
        meta.get("width_px"), meta.get("height_px"),
    )


def _build_summary(
    detection_id: str,
    meta: dict,
    distance_to_centroid: float | None = None,
    similarity: float | None = None,
    neighbor_agreement: float | None = None,
    neighbor_top_label: str | None = None,
    neighbor_top_scientific_name: str | None = None,
    neighbor_top_common_name: str | None = None,
) -> dict:
    """Build detection summary dict (matches DetectionSummary schema)."""
    return {
        "detection_id": detection_id,
        "file_id": meta["file_id"],
        "label": meta["label"],
        "label_taxonomy_id": meta.get("label_taxonomy_id"),
        "label_confidence": meta["label_confidence"],
        "scientific_name": meta.get("scientific_name"),
        "common_name": meta.get("common_name"),
        "confidence": meta["confidence"],
        "category": meta["category"],
        "verified": meta["verified"],
        "classification_method": meta["classification_method"],
        "distance_to_centroid": distance_to_centroid,
        "similarity": similarity,
        "neighbor_agreement": neighbor_agreement,
        "neighbor_top_label": neighbor_top_label,
        "neighbor_top_scientific_name": neighbor_top_scientific_name,
        "neighbor_top_common_name": neighbor_top_common_name,
        "site_name": meta.get("site_name"),
        "deployment_id": meta.get("deployment_id"),
        "captured_at_local": meta.get("captured_at_local"),
        "sequence_id": meta.get("sequence_id"),
        "sequence_start_local": meta.get("sequence_start_local"),
        "crop_url": f"/api/detections/{detection_id}/crop?size=200",
        "crop_bbox": _compute_crop_bbox(meta),
        "frame_number": meta.get("frame_number"),
        "track_id": meta.get("track_id"),
        "track_frames": meta.get("track_frames"),
        "file_flagged": meta.get("file_flagged", False),
        "file_favorited": meta.get("file_favorited", False),
    }


# ── Nearest neighbours: one lookup, read by the walk and the vote ────────

def _nearest_neighbors(
    vectors: np.ndarray, k: int, *, progress_phase: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Every vector's ``k`` nearest neighbours: ``(similarities, indices)``,
    one row per vector, most similar first. A vector is its own nearest
    neighbour, so it is normally column 0.

    The one neighbour search of the sort paths. It asks in batches: a
    batch of queries is one matrix product, which is what made the walk
    about seven times faster than one search per step (see "The
    similarity order" in DEVELOPERS.md). The similarity sort looks up
    ``WALK_NEIGHBORS`` once and both the walk and the vote read that
    table; the vote alone needs only ``VOTE_NEIGHBORS + 1``.
    """
    n = len(vectors)
    k = min(k, n)
    similarities = np.empty((n, k), dtype=np.float32)
    neighbors = np.empty((n, k), dtype=np.int64)
    if n == 0:
        return similarities, neighbors

    import faiss

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    if progress_phase:
        _emit_progress(progress_phase, 0, n)
    for start in range(0, n, NEIGHBOR_SEARCH_CHUNK):
        end = min(start + NEIGHBOR_SEARCH_CHUNK, n)
        similarities[start:end], neighbors[start:end] = index.search(
            vectors[start:end], k
        )
        if progress_phase:
            _emit_progress(progress_phase, end, n)
    return similarities, neighbors


def _greedy_walk(
    vectors: np.ndarray,
    similarities: np.ndarray,
    neighbors: np.ndarray,
    *,
    progress_phase: str | None = None,
) -> list[int]:
    """Greedy nearest-neighbour chain over ``vectors``: start at a dense
    seed, then always jump to the nearest unvisited neighbour, so adjacent
    positions in the returned order look alike. Used for the per-detection
    similarity sort and for ordering sequences by their representative
    vectors. Emits progress only when ``progress_phase`` is set (the
    detection walk; the sequence walk is a handful of vectors and needs
    none).

    ``similarities`` and ``neighbors`` are the table from
    ``_nearest_neighbors``. A step reads it; only when every looked-up
    neighbour is already placed does it compare the vector with all the
    others. The order is the one a search per step gives.

    The seed is the densest vector: the one with the highest summed
    similarity to its ten nearest neighbours. The vector closest to the
    centroid was tried first; on a set that spans several clusters the
    centroid lies between them, so the walk opened on an oddity and its
    first row read as noise. The densest vector starts it inside the
    largest coherent region.
    """
    n = len(vectors)
    if n == 0:
        return []

    # Column 0 is the vector itself (similarity 1); the next ten are its
    # immediate neighbourhood.
    current = int(similarities[:, 1:11].sum(axis=1).argmax())

    if progress_phase:
        _emit_progress(progress_phase, 0, n)

    visited = np.zeros(n, dtype=bool)
    order = np.empty(n, dtype=np.int64)
    for step in range(n):
        order[step] = current
        visited[current] = True

        if progress_phase and (step + 1) % PROGRESS_LOOP_EVERY == 0:
            _emit_progress(progress_phase, step + 1, n)

        if step == n - 1:
            break

        unvisited = neighbors[current][~visited[neighbors[current]]]
        if len(unvisited):
            current = int(unvisited[0])
        else:
            # Every looked-up neighbour is placed: take the nearest of all
            # that are left.
            to_all = vectors @ vectors[current]
            to_all[visited] = -np.inf
            current = int(to_all.argmax())

    if progress_phase:
        _emit_progress(progress_phase, n, n)

    return order.tolist()


def _greedy_order(vectors: np.ndarray) -> list[int]:
    """The greedy nearest-neighbour chain order of ``vectors``.

    For callers that need the order and nothing else (the sequence sort).
    The similarity sort makes the same two calls itself, because its
    neighbour table also feeds the vote. Having the sequence sort's FAISS
    use behind this one function also lets its logic be unit-tested
    without FAISS, by patching it.
    """
    return _greedy_walk(vectors, *_nearest_neighbors(vectors, WALK_NEIGHBORS))


def _compute_neighbor_signals(
    neighbors: np.ndarray,
    label_list: list[str | None],
    db_path: str,
    project_id: str,
) -> tuple[np.ndarray, list[str | None]]:
    """Compute neighbour agreement + a per-detection label suggestion.

    ``neighbors`` is the index table from ``_nearest_neighbors``, at
    least ``VOTE_NEIGHBORS + 1`` wide where there are that many vectors;
    wider is fine, only the nearest ones vote. For each detection, its
    ``VOTE_NEIGHBORS`` nearest neighbours score how many share its label
    (agreement, in [0, 1]), and the most common neighbour label becomes
    a candidate suggestion. The candidate is kept only when
    `_is_useful_suggestion` says so: descendant or same-rank lateral.
    Broader-rank suggestions, no-op suggestions, and suggestions
    without taxonomy info collapse to `None`. Verified detections are
    not special-cased here, callers decide what to do with the signals.

    Shared by `do_sort` (drives the suggestions sort) and `do_cohorts`
    (drives the cohort review panel).
    """
    n = len(label_list)
    if n == 0:
        return np.zeros(0, dtype=np.float32), []

    # One more than the voters: the first result is the detection itself.
    voters = neighbors[:, : VOTE_NEIGHBORS + 1]

    agreement_scores = np.zeros(n, dtype=np.float32)
    top_labels: list[str | None] = [None] * n
    for i in range(n):
        current_label = label_list[i]
        matches = 0
        count = 0
        neighbor_labels: list[str] = []
        for j in voters[i]:
            if j < 0 or j == i:
                continue
            count += 1
            if label_list[j]:
                neighbor_labels.append(label_list[j])
            if label_list[j] == current_label:
                matches += 1
        agreement_scores[i] = matches / count if count > 0 else 1.0
        if neighbor_labels:
            top_label, top_count = Counter(neighbor_labels).most_common(1)[0]
            # Plurality is too weak: a 3/10 winner produces noisy
            # suggestions. Require a clear majority share before
            # surfacing the candidate.
            if top_count / len(neighbor_labels) >= NEIGHBOR_MAJORITY_FRACTION:
                top_labels[i] = top_label

    # Taxonomy filter: keep descendant promotions (canis → domestic dog)
    # and same-rank swaps (grey fox → coyote, which is the most common
    # model-error pattern), drop broader-rank suggestions (grey fox →
    # mammals). The agreement score is left untouched.
    label_to_taxonomy = _load_label_taxonomy(db_path, project_id, label_list)
    for i in range(n):
        suggested = top_labels[i]
        current = label_list[i]
        if not suggested or suggested == current:
            top_labels[i] = None
            continue
        if not _is_useful_suggestion(
            label_to_taxonomy.get(suggested),
            label_to_taxonomy.get(current),
        ):
            top_labels[i] = None

    return agreement_scores, top_labels


# ── Sequence sort ordered by similarity ─────────────────────────────────────


def _order_sequences_by_similarity(
    det_ids: list[str],
    metas: list[dict],
    has_embedding: set[str],
    load_vectors: Callable[[list[str]], dict[str, np.ndarray]],
    max_embeddings: int = MAX_EMBEDDINGS,
) -> list[int]:
    """Order detections for "Sort by sequence" using embedding similarity.

    Sequences stay atomic: a whole sequence's detections stay together, in
    capture-sequence order. The sequences themselves are ordered by a
    greedy nearest-neighbour walk over one representative vector each,
    so visually similar (usually same-species) sequences sit next to each
    other. Each sequence's representative is its most-confident detection
    that has an embedding. Sequences with no embedded detection (nothing to
    compare) fall to a chronological, camera-grouped tail; detections
    with no sequence go last.

    ``has_embedding`` is the set of ``det_ids`` that have a vector;
    ``load_vectors`` fetches vectors for a list of ids. Only the chosen
    representatives (one per sequence) are loaded, not every embedded
    detection.

    Returns the final index order into ``metas`` / ``det_ids``.
    """
    from observation_sort import order_sequences_by_deployment

    # Baseline: chronological, grouped by camera (within a sequence by
    # position, no-sequence last). The similarity walk overrides the order
    # of sequences that have a representative; sequences without one keep this
    # baseline, so the embedless tail is camera-grouped just like the
    # no-embedding fallback. Single-deployment folder runs reduce to
    # plain chronological.
    base_order = order_sequences_by_deployment(metas)

    # Group baseline indices by sequence, preserving first-seen (= time)
    # sequence order and the position within a sequence.
    sequence_to_indices: dict[str, list[int]] = {}
    sequences_in_baseline_order: list[str] = []
    no_sequence: list[int] = []
    for i in base_order:
        eid = metas[i].get("sequence_id")
        if not eid:
            no_sequence.append(i)
            continue
        if eid not in sequence_to_indices:
            sequence_to_indices[eid] = []
            sequences_in_baseline_order.append(eid)
        sequence_to_indices[eid].append(i)

    # Representative detection per sequence: the most-confident one that has
    # an embedding. No averaging, so a mixed sequence places by its clearest
    # crop instead of a meaningless centroid.
    rep_det: dict[str, str] = {}
    for eid, idxs in sequence_to_indices.items():
        best_i = -1
        best_conf = -1.0
        for i in idxs:
            if det_ids[i] in has_embedding:
                conf = metas[i].get("confidence") or 0.0
                if conf > best_conf:
                    best_conf = conf
                    best_i = i
        if best_i >= 0:
            rep_det[eid] = det_ids[best_i]

    # Load vectors for just the representatives, then greedy-walk the
    # sequences that have one. Cap the walk at the FAISS budget: only the
    # first `max_embeddings` sequences (baseline / time order) are similarity
    # ordered; any beyond that keep their baseline order in the tail, so a
    # project with more sequences than the budget still loads.
    rep_eids = [eid for eid in sequences_in_baseline_order if eid in rep_det]
    walk_eids = rep_eids[:max_embeddings]
    rep_vectors = load_vectors([rep_det[eid] for eid in walk_eids])
    walk_eids = [eid for eid in walk_eids if rep_det[eid] in rep_vectors]
    if len(walk_eids) >= 2:
        mat = np.stack([rep_vectors[rep_det[eid]] for eid in walk_eids])
        ordered_rep_eids = [walk_eids[j] for j in _greedy_order(mat)]
    else:
        ordered_rep_eids = walk_eids

    # Assemble: similarity-ordered sequences first, remaining (rep-less)
    # sequences in time order, no-sequence detections last.
    emitted = set(ordered_rep_eids)
    final: list[int] = []
    for eid in ordered_rep_eids:
        final.extend(sequence_to_indices[eid])
    for eid in sequences_in_baseline_order:
        if eid not in emitted:
            final.extend(sequence_to_indices[eid])
    final.extend(no_sequence)
    return final


# ── Similarity sort ──────────────────────────────────────────────────────

def _empty_result() -> dict:
    """The nothing-matched result, in the shape every caller expects."""
    return {
        "detections": [],
        "total_detections": 0,
        "total_loaded": 0,
        "total_matching": 0,
    }


def do_sort(db_path: str, project_id: str, params: dict) -> dict:
    """Sort detections for the Observations grid, chosen by ``params["sort"]``:

    - `similarity` (default): loads embeddings and does a greedy
      nearest-neighbour walk (via FAISS) so adjacent tiles look alike.
    - `sequences`: groups detections by sequence and orders the sequences by the
      similarity of one representative crop each (embedded or not).
    - `suggestions`: cohort-grouped review mode. Filters to unverified
      detections that carry a descendant-promotion suggestion, groups
      them by `(label, suggested_label, category)`, and orders cohorts
      by descending count. Skips the greedy walk because the embedding
      chain is irrelevant here.

    **Three counts come back, and they are not interchangeable.**

    - ``total_matching`` is the uncapped size of the pool the filters
      select.
    - ``total_loaded`` is how many of those rows this run actually read,
      i.e. ``min(total_matching, cap)``. **This is the only one that says
      whether the cap bit**, so ``total_matching > total_loaded`` is the
      one correct test for "the result was truncated".
    - ``total_detections`` is how many detections the sort returned. It
      equals ``total_loaded`` for `similarity` and `sequences`, which return
      every row they loaded, but `suggestions` narrows to cohort members
      by design and returns far fewer.

    That last difference is why ``total_loaded`` exists. The UI used to
    read truncation off ``total_matching > total_detections``, which is
    right for two sorts and wrong for the third: suggestions showed
    "showing the newest 8 of 814, capped to stay responsive" on a pool
    nowhere near the cap.
    """
    # `observation_sort` is a sibling file. Python prepends the running
    # script's dir to sys.path[0], so this resolves without the full
    # `app.ml.inference.*` package import (which would require pydantic
    # and other main-backend deps the conda ML env does not have).
    from observation_sort import VALID_SORTS, suggestions_order

    filters = params.get("filters", {})
    sort_mode = params.get("sort", "similarity")
    max_detections = int(params.get("max_detections", MAX_DETECTIONS))
    if sort_mode not in VALID_SORTS:
        raise ValueError(f"Unknown sort mode: {sort_mode}")
    # Suggestions need no walk, so they get the larger neighbour-vote budget.
    default_cap = (
        MAX_SUGGESTION_EMBEDDINGS if sort_mode == "suggestions" else MAX_EMBEDDINGS
    )
    max_embeddings = int(params.get("max_embeddings", default_cap))

    # "Sort by sequence": always show the full detection population grouped
    # by sequence (embedded or not). With embeddings, order the still-atomic
    # sequences by similarity of their representative crops so same-species
    # sequences sit together; without embeddings, keep chronological order.
    if sort_mode == "sequences":
        det_ids, metas, total_matching = _load_metadata(
            db_path, project_id, filters, max_detections=max_detections
        )
        if not det_ids:
            return _empty_result()
        # Order sequences by similarity of one representative crop each,
        # loading only those rep vectors (not every embedded detection).
        # With no embeddings this falls back to chronological, camera-grouped
        # order; a single-deployment folder run reduces to plain chronological.
        final_order = _order_sequences_by_similarity(
            det_ids,
            metas,
            _load_embedding_presence(db_path, project_id, filters),
            lambda ids: _load_vectors_by_id(db_path, ids),
            max_embeddings=max_embeddings,
        )
        detections = [
            _build_summary(det_ids[i], metas[i]) for i in final_order
        ]
        return {
            "detections": detections,
            "total_detections": len(final_order),
            "total_loaded": len(det_ids),
            "total_matching": total_matching,
        }

    # similarity / suggestions: load embeddings and look up neighbours.
    vectors, det_ids, metas, total_matching = _load_embeddings(
        db_path, project_id, filters, max_embeddings=max_embeddings
    )

    n = len(det_ids)
    if n == 0:
        return _empty_result()

    # Single detection — no sorting needed. Suggestions mode also
    # falls through here because a lone detection has no neighbours to
    # disagree with, so there's nothing to review.
    if n == 1:
        if sort_mode == "suggestions":
            return {
                "detections": [],
                "total_detections": 0,
                "total_loaded": n,
                "total_matching": total_matching,
            }
        return {
            "detections": [_build_summary(det_ids[0], metas[0])],
            "total_detections": 1,
            "total_loaded": n,
            "total_matching": total_matching,
        }

    # One neighbour lookup serves both the walk and the vote. The walk
    # only matters for the `similarity` order, and it is what needs the
    # wide table, so suggestions look up no more than the vote reads.
    similarity_order: list[int] = []
    if sort_mode == "similarity":
        similarities, neighbors = _nearest_neighbors(
            vectors, WALK_NEIGHBORS, progress_phase="neighbors"
        )
        similarity_order = _greedy_walk(
            vectors, similarities, neighbors, progress_phase="sort"
        )
    else:
        _, neighbors = _nearest_neighbors(
            vectors, VOTE_NEIGHBORS + 1, progress_phase="neighbors"
        )

    # Per-detection neighbour signals (agreement + descendant-filtered
    # suggestion). Shared with do_cohorts so the two paths can never
    # drift in how the suspicious flag and the promotion suggestion
    # are computed.
    label_list = [metas[i]["label"] for i in range(n)]
    agreement_scores, top_labels = _compute_neighbor_signals(
        neighbors, label_list, db_path, project_id
    )

    if sort_mode == "suggestions":
        # Cohort-grouped review order. Filters the result set to the
        # cohort members in passing, so `total_detections` reflects the
        # filtered view rather than the project-wide population. The
        # `min_count` / `max_cohorts` defaults mirror the cohorts
        # endpoint so the toolbar's count signal matches what the grid
        # actually shows.
        final_order = suggestions_order(
            metas,
            top_labels,
            agreement_scores.tolist(),
            min_count=int(params.get("min_count", 8)),
            max_cohorts=int(params.get("max_cohorts", 200)),
        )
    else:
        # similarity: the greedy-walk order.
        final_order = similarity_order

    # Map raw label string → scientific / common name from the same
    # project's taxonomy. Used to render the suggested neighbor label with
    # the same display names shown elsewhere in the UI, instead of the raw
    # model class name (e.g. "M. meles" instead of "badger").
    label_to_scientific: dict[str, str] = {}
    label_to_common: dict[str, str] = {}
    for m in metas:
        label = m.get("label")
        if not label:
            continue
        sci = m.get("scientific_name")
        if sci and label not in label_to_scientific:
            label_to_scientific[label] = sci
        common = m.get("common_name")
        if common and label not in label_to_common:
            label_to_common[label] = common

    detections = [
        _build_summary(
            det_ids[i], metas[i],
            neighbor_agreement=float(agreement_scores[i]),
            neighbor_top_label=top_labels[i],
            neighbor_top_scientific_name=(
                label_to_scientific.get(top_labels[i]) if top_labels[i] else None
            ),
            neighbor_top_common_name=(
                label_to_common.get(top_labels[i]) if top_labels[i] else None
            ),
        )
        for i in final_order
    ]

    return {
        "detections": detections,
        "total_detections": len(final_order),
        "total_loaded": n,
        "total_matching": total_matching,
    }


# ── Cohorts ──────────────────────────────────────────────────────────────

def do_cohorts(db_path: str, project_id: str, params: dict) -> dict:
    """Group descendant-promotion suggestions for the cohort review panel.

    Loads every embedded detection in the project that passes the
    caller-supplied filters (the scope, sites and dates, plus the
    project's `(confidence >= threshold OR verified)` floor, set by the
    service layer so the pill counts the same population the suggestions
    grid will actually load). Runs the same neighbour-agreement + strict-
    descendant pass as do_sort, and buckets unverified detections with
    a surviving suggestion by `(current_label, suggested_label,
    category)`. Returns the top `max_cohorts` cohorts (default 200)
    with at least `min_count` members each (default 8), ordered by
    descending count.

    Each cohort's `detection_ids` list is sorted by ascending neighbour
    agreement, so the frontend's thumbnail strip leads with the crops
    whose neighbours disagree most strongly, which are the clearest
    candidates for a one-click promotion.
    """
    min_count = int(params.get("min_count", 8))
    max_cohorts = int(params.get("max_cohorts", 200))
    if min_count < 1:
        raise ValueError(f"min_count must be >= 1, got {min_count}")
    if max_cohorts < 1:
        raise ValueError(f"max_cohorts must be >= 1, got {max_cohorts}")

    filters = params.get("filters", {})
    # Same budget as the suggestions sort, so the badge counts the pool
    # that "Review" searches.
    max_embeddings = int(params.get("max_embeddings", MAX_SUGGESTION_EMBEDDINGS))
    vectors, det_ids, metas, _ = _load_embeddings(
        db_path, project_id, filters, max_embeddings=max_embeddings
    )

    n = len(det_ids)
    if n < 2:
        # Fewer than two embeddings: no neighbour structure to learn from.
        return {"cohorts": []}

    _, neighbors = _nearest_neighbors(
        vectors, VOTE_NEIGHBORS + 1, progress_phase="neighbors"
    )
    label_list = [metas[i]["label"] for i in range(n)]
    agreement_scores, top_labels = _compute_neighbor_signals(
        neighbors, label_list, db_path, project_id
    )

    return {
        "cohorts": _group_cohorts(
            det_ids,
            metas,
            agreement_scores,
            top_labels,
            min_count,
            max_cohorts,
        )
    }


def _group_cohorts(
    det_ids: list[str],
    metas: list[dict],
    agreement_scores: np.ndarray,
    top_labels: list[str | None],
    min_count: int,
    max_cohorts: int,
) -> list[dict]:
    """Pure grouping pass for do_cohorts. Unit-testable without FAISS.

    Walks per-detection signals, buckets unverified detections with a
    surviving descendant suggestion by `(current_label, suggested_label,
    category)`, drops cohorts under `min_count`, sorts by descending
    count, and returns the first `max_cohorts`. Members inside each
    cohort are sorted by ascending neighbour agreement.

    The key normalises `None` to the empty string so dict hashing is
    well-defined; each cohort row preserves the original (possibly
    None) `current_label` and `category` for the relabel call.
    """
    label_to_scientific: dict[str, str] = {}
    label_to_common: dict[str, str] = {}
    for m in metas:
        label = m.get("label")
        if not label:
            continue
        sci = m.get("scientific_name")
        if sci and label not in label_to_scientific:
            label_to_scientific[label] = sci
        common = m.get("common_name")
        if common and label not in label_to_common:
            label_to_common[label] = common

    cohorts: dict[tuple[str, str, str], dict] = {}
    for i, det_id in enumerate(det_ids):
        if metas[i].get("verified"):
            continue
        # User dismissed this crop's suggestion: keep it as a neighbour
        # vote (it's still in metas) but never make it a cohort member.
        if metas[i].get("suggestion_dismissed"):
            continue
        suggested = top_labels[i]
        if not suggested:
            continue
        current_label = metas[i].get("label")
        category = metas[i].get("category")
        key = (current_label or "", suggested, category or "")
        bucket = cohorts.get(key)
        if bucket is None:
            bucket = {
                "current_label": current_label,
                # Carry the taxonomy id so the panel's "Review crops"
                # navigation can drop the user into the existing
                # Observations label filter (which takes taxonomy ids).
                "current_label_taxonomy_id": metas[i].get("label_taxonomy_id"),
                "current_scientific_name": label_to_scientific.get(current_label or ""),
                "current_common_name": label_to_common.get(current_label or ""),
                "suggested_label": suggested,
                "suggested_scientific_name": label_to_scientific.get(suggested),
                "suggested_common_name": label_to_common.get(suggested),
                "category": category,
                "members": [],
            }
            cohorts[key] = bucket
        bucket["members"].append((float(agreement_scores[i]), det_id))

    output: list[dict] = []
    for bucket in cohorts.values():
        if len(bucket["members"]) < min_count:
            continue
        bucket["members"].sort(key=lambda pair: pair[0])
        output.append(
            {
                "current_label": bucket["current_label"],
                "current_label_taxonomy_id": bucket["current_label_taxonomy_id"],
                "current_scientific_name": bucket["current_scientific_name"],
                "current_common_name": bucket["current_common_name"],
                "suggested_label": bucket["suggested_label"],
                "suggested_scientific_name": bucket["suggested_scientific_name"],
                "suggested_common_name": bucket["suggested_common_name"],
                "category": bucket["category"],
                "count": len(bucket["members"]),
                "detection_ids": [det_id for _, det_id in bucket["members"]],
            }
        )

    output.sort(key=lambda c: -c["count"])
    return output[:max_cohorts]


# ── Search ───────────────────────────────────────────────────────────────

def _search(
    anchor_vector: np.ndarray,
    vectors: np.ndarray,
    limit: int = 100,
    threshold: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """FAISS inner-product search. Returns (indices, similarities).

    Up to ``limit + 1`` of them: the anchor is its own nearest neighbour
    when it is in the pool, and the caller drops it before cutting to
    ``limit``. Cutting here first handed back one result too few.
    """
    import faiss

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    k = min(limit + 1, len(vectors))
    similarities, indices = index.search(anchor_vector.reshape(1, -1), k)

    sims = similarities[0]
    idxs = indices[0]

    mask = sims >= threshold
    return idxs[mask], sims[mask]


def _load_anchor_embedding(
    db_path: str, project_id: str, detection_id: str
) -> tuple[np.ndarray, dict]:
    """Load the anchor's embedding and metadata when the pool lacks it.

    The pool is the filtered, capped set, so the anchor is often outside
    it: find similar searches unverified crops only, and a verified
    example is none of those. It is read through the query every card is
    read through, with no filters, so it carries every card field.
    """
    sql, params = _build_query(project_id, {})
    sql += " AND de.detection_id = ?"

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(sql, [*params, detection_id]).fetchone()
    finally:
        conn.close()

    if not row:
        # Reaches the user as it is: the default sort also lists crops
        # that were never embedded, such as a box drawn by hand.
        raise ValueError(
            "This detection has no embedding, so there is nothing to compare it with."
        )

    vec = np.frombuffer(row["vector"], dtype=np.float16).astype(np.float32)
    l2_norm = row["l2_norm"]
    if l2_norm and l2_norm > 0:
        vec = vec / l2_norm

    return vec, _row_to_meta(row)


def do_search(db_path: str, project_id: str, params: dict) -> dict:
    """Find the crops that look most like the anchor, most similar first.

    ``total_loaded`` and ``total_matching`` mean what they mean in
    ``do_sort``: the pool this run read and the uncapped pool the filters
    select. ``total_matching > total_loaded`` says the cap bit, so older
    crops were not searched.
    """
    anchor_id = params["anchor_detection_id"]
    filters = params.get("filters", {})
    limit = params.get("limit", 100)
    threshold = params.get("threshold", 0.0)
    # One search and no walk, so the larger budget (see the top of the file).
    max_embeddings = int(params.get("max_embeddings", MAX_SUGGESTION_EMBEDDINGS))

    vectors, det_ids, metas, total_matching = _load_embeddings(
        db_path, project_id, filters, max_embeddings=max_embeddings
    )
    counts = {"total_loaded": len(det_ids), "total_matching": total_matching}

    # Find or load anchor
    anchor_idx = None
    if anchor_id in det_ids:
        anchor_idx = det_ids.index(anchor_id)

    if anchor_idx is not None:
        anchor_vector = vectors[anchor_idx]
        anchor_meta = metas[anchor_idx]
    else:
        anchor_vector, anchor_meta = _load_anchor_embedding(
            db_path, project_id, anchor_id
        )

    anchor_summary = _build_summary(anchor_id, anchor_meta, similarity=1.0)

    if len(vectors) == 0:
        return {
            "anchor": anchor_summary,
            "results": [],
            "total_results": 0,
            "threshold_applied": threshold,
            **counts,
        }

    indices, similarities = _search(anchor_vector, vectors, limit=limit, threshold=threshold)

    results = []
    for idx, sim in zip(indices, similarities, strict=False):
        idx = int(idx)
        if det_ids[idx] == anchor_id:
            continue
        results.append(
            _build_summary(det_ids[idx], metas[idx], similarity=float(sim))
        )
    results = results[:limit]

    return {
        "anchor": anchor_summary,
        "results": results,
        "total_results": len(results),
        "threshold_applied": threshold,
        **counts,
    }


# ── Main ─────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Similarity computation (FAISS)")
    parser.add_argument("--db-path", required=True, help="Path to SQLite database")
    parser.add_argument("--project-id", required=True, help="Project UUID")
    parser.add_argument(
        "--operation", required=True, choices=["sort", "search", "cohorts"]
    )
    parser.add_argument("--params", required=True, help="JSON string with operation parameters")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    params = json.loads(args.params)

    if args.operation == "sort":
        result = do_sort(args.db_path, args.project_id, params)
    elif args.operation == "search":
        result = do_search(args.db_path, args.project_id, params)
    elif args.operation == "cohorts":
        result = do_cohorts(args.db_path, args.project_id, params)
    else:
        _emit_event({"type": "error", "message": f"Unknown operation: {args.operation}"})
        sys.exit(1)

    _emit_event({"type": "result", **result})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # Surface a structured error event so the parent can render it
        # inline. Stderr is reserved for actual log noise; everything
        # the parent should react to goes via NDJSON on stdout.
        _emit_event({"type": "error", "message": str(e)})
        sys.exit(1)
