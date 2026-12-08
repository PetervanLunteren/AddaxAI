"""Tests for the /api/projects/{project_id}/export endpoints."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import sqlite3
import tempfile
import uuid
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from app.api.crud import export_formats
from app.models import File
from app.models.label_taxonomy import LabelTaxonomy
from tests.conftest import (
    make_deployment,
    make_detection,
    make_file,
    make_project,
    make_sequence_with_files,
    make_site,
    make_track,
    make_video_box,
)


@dataclass
class _Written:
    """One exported table read back from the folder the export wrote, with
    the status code and detail the endpoint answered. The tests read rows,
    not HTTP, so this keeps their assertions independent of how a table
    reaches the user."""

    status_code: int
    content: bytes = b""
    detail: object = None

    def json(self) -> dict[str, object]:
        return {"detail": self.detail}

    @property
    def text(self) -> str:
        return str(self.detail)


_TABLE_FILE = {
    "summary": "summary",
    "observations": "counts",
    "detections": "detections",
    "files": "files",
    "deployments": "deployments",
    "frames": "frames",
}


def _export(
    client,
    project_id: str,
    table: str,
    fmt: str = "csv",
    deployment_ids: list[str] | None = None,
) -> _Written:
    """Run an export the way the dialog does, into a fresh folder, and read
    back the file for ``table``. ``spatial`` reads the one spatial file;
    any table in ``xlsx`` reads the five-sheet workbook."""
    out = tempfile.mkdtemp()
    body: dict[str, object] = {"output_dir": out, "format": fmt, "include_frames": True}
    if deployment_ids is not None:
        body["deployment_ids"] = deployment_ids
    endpoint = "spatial" if table == "spatial" else "tables"
    resp = client.post(f"/api/projects/{project_id}/export/{endpoint}", json=body)
    if resp.status_code != 200:
        return _Written(resp.status_code, detail=resp.json().get("detail"))
    files = resp.json()["files"]
    name = (
        files[0]
        if endpoint == "spatial" or fmt == "xlsx"
        else next(n for n in files if n.startswith(f"{_TABLE_FILE[table]}-"))
    )
    return _Written(200, (Path(out) / name).read_bytes())


def _run_camtrap_dp_export(client, db, project_id: str, **body: object) -> _Written:
    """Drive the prepare -> worker cycle and read back the ZIP it wrote.

    The prepare endpoint registers the worker and waits for a frontend
    "ready" signal; with no WebSocket here, the worker is run directly on
    a session bound to the shared test engine (its `finally: db.close()`
    would otherwise detach the fixture's session).
    """
    out = tempfile.mkdtemp()
    prepare = client.post(
        f"/api/projects/{project_id}/export/camtrap-dp/prepare",
        json={"output_dir": out, **body},
    )
    assert prepare.status_code == 202, prepare.text
    job_id = prepare.json()["job_id"]

    from sqlalchemy.orm import sessionmaker

    from app.workers import camtrap_export_worker
    from tests.conftest import _engine  # noqa: PLC2701 — shared in-memory engine

    worker_session_factory = sessionmaker(bind=_engine)

    def _fake_get_db():
        s = worker_session_factory()
        try:
            yield s
        finally:
            s.close()

    db.commit()
    with patch.object(camtrap_export_worker, "get_db", _fake_get_db):
        asyncio.run(camtrap_export_worker.process_camtrap_export_job(job_id))

    written = list(Path(out).iterdir())
    assert len(written) == 1 and written[0].name.startswith("camtrap-dp-")
    return _Written(200, written[0].read_bytes())

# ---------------------------------------------------------------------------
# Factory sugar
# ---------------------------------------------------------------------------


def _build_simple_project(db, *, timezone: str = "UTC", counting_threshold: float = 0.5):
    project = make_project(db, timezone=timezone, counting_threshold=counting_threshold)
    site = make_site(db, project_id=project.id, name="alpha", latitude=52.1, longitude=5.1)
    deployment = make_deployment(
        db,
        site_id=site.id,
        start_date_local=date(2024, 6, 1),
        end_date_local=date(2024, 6, 10),
        camera_model="Cam-X",
        camera_serial="SN-1",
    )
    db.commit()
    return project, site, deployment


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def test_export_detections_csv_happy_path(client, db):
    project, _site, deployment = _build_simple_project(db, timezone="Europe/Amsterdam")
    f_june = make_file(
        db,
        deployment_id=deployment.id,
        captured_at_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    make_detection(db, file_id=f_june.id, category="animal", confidence=0.9, label="deer")
    make_detection(db, file_id=f_june.id, category="animal", confidence=0.7, label="deer")
    make_detection(db, file_id=f_june.id, category="person", confidence=0.95)
    f_dec = make_file(
        db,
        deployment_id=deployment.id,
        captured_at_local=datetime(2024, 12, 15, 3, 0, 0),
        observation_type="blank",
    )
    db.commit()

    resp = _export(client, project.id, "detections", "csv")
    assert resp.status_code == 200

    rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    headers = rows[0]
    # One row per box, and every row reads on its own: the row's id, then
    # the context block (site, deployment, sequence, file) broad to specific,
    # then the detection's own fields. The block is the same, in the same
    # order, in files.csv and counts.csv.
    assert headers == [
        "detection_id",
        "site_name", "latitude", "longitude", "site_tags",
        "deployment_id", "deployment_start", "deployment_end", "deployment_tags",
        "sequence_id", "sequence_start", "sequence_end",
        "file_id", "relative_path", "datetime", "image_width", "image_height",
        "detection_category", "detection_confidence",
        "classification_label", "classification_confidence",
        "ai_classification_label", "ai_classification_confidence",
        "classification_method", "is_verified",
        "taxon_class", "taxon_order", "taxon_family", "taxon_genus",
        "taxon_species", "taxon_variant", "scientific_name", "common_name",
        "frame_number", "track_id",
        "track_start_frame", "track_end_frame", "track_frame_count",
        "track_start_time", "track_end_time", "track_duration_seconds",
        "bbox_x", "bbox_y", "bbox_width", "bbox_height",
        "distance_m",
    ]
    cls_i = headers.index("classification_label")
    cat_i = headers.index("detection_category")
    conf_i = headers.index("detection_confidence")

    data = rows[1:]
    # One row per real detection: 2 deer + 1 person. The empty December
    # file produces no detection row (it lives in the Files export).
    assert len(data) == 3
    assert all(r[cat_i] != "blank" for r in data)
    assert f_dec.id not in {r[headers.index("file_id")] for r in data}
    # Photos have no frame, no track and no track span.
    track_cols = [h for h in headers if h.startswith("track_")]
    assert all(r[headers.index(h)] == "" for r in data for h in track_cols)

    # Each deer detection keeps its own confidence (no max-aggregation).
    deer = [r for r in data if r[cls_i] == "deer"]
    assert len(deer) == 2
    assert sorted(float(r[conf_i]) for r in deer) == pytest.approx([0.7, 0.9], abs=1e-4)

    # Person: detected but not species-classified, so classification is empty.
    person = next(r for r in data if r[cat_i] == "person")
    assert float(person[conf_i]) == pytest.approx(0.95, abs=1e-4)
    assert person[cls_i] == ""


def test_export_detections_records_ai_vs_human_labels(client, db):
    """The detections CSV keeps the AI's original call alongside the
    current (possibly human-corrected) label, so a correction is visible."""
    project, _site, deployment = _build_simple_project(db)
    f = make_file(
        db, deployment_id=deployment.id, captured_at_local=datetime(2024, 6, 1, 9, 0, 0)
    )
    # AI said "wallaby"; a human later corrected it to "possum" and verified.
    make_detection(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.9,
        label="possum",
        label_confidence=1.0,
        original_label="wallaby",
        original_label_confidence=0.42,
        classification_method="human",
        verified=True,
    )
    db.commit()

    resp = _export(client, project.id, "detections", "csv")
    assert resp.status_code == 200
    rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    headers, data = rows[0], rows[1:]
    row = data[0]

    def cell(name: str) -> str:
        return row[headers.index(name)]

    assert cell("classification_label") == "possum"       # current
    assert cell("ai_classification_label") == "wallaby"    # AI's final call, retained
    assert float(cell("ai_classification_confidence")) == pytest.approx(0.42)
    assert cell("classification_method") == "human"
    assert cell("is_verified") == "TRUE"


def test_export_ai_label_matches_current_when_unverified(client, db):
    """For an untouched machine detection, ai_classification_label equals
    classification_label: both show the surfaced (post-rollup) call, so the
    export never exposes a label the user never saw."""
    project, _site, deployment = _build_simple_project(db)
    f = make_file(
        db, deployment_id=deployment.id, captured_at_local=datetime(2024, 6, 1, 9, 0, 0)
    )
    # Machine-final label mirrored into original_label (what postprocessing does).
    make_detection(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.9,
        label="equidae",
        label_confidence=0.98,
        original_label="equidae",
        original_label_confidence=0.98,
        classification_method="machine",
        verified=False,
    )
    db.commit()

    resp = _export(client, project.id, "detections", "csv")
    assert resp.status_code == 200
    rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    headers, data = rows[0], rows[1:]
    row = data[0]

    def cell(name: str) -> str:
        return row[headers.index(name)]

    assert cell("classification_label") == "equidae"
    assert cell("ai_classification_label") == "equidae"   # same as current
    assert cell("classification_method") == "machine"
    assert cell("is_verified") == "FALSE"


def test_export_scope_by_site_and_deployment(client, db):
    """Exports narrow to a site (all its deployments) or a specific
    deployment; no scope exports the whole project."""
    project = make_project(db)
    site_a = make_site(db, project_id=project.id, name="alpha")
    site_b = make_site(db, project_id=project.id, name="beta")
    dep_a = make_deployment(db, site_id=site_a.id)
    dep_b = make_deployment(db, site_id=site_b.id)
    f_a = make_file(
        db, deployment_id=dep_a.id, captured_at_local=datetime(2024, 6, 1, 9, 0, 0)
    )
    f_b = make_file(
        db, deployment_id=dep_b.id, captured_at_local=datetime(2024, 6, 2, 9, 0, 0)
    )
    make_detection(db, file_id=f_a.id, category="animal", confidence=0.9, label="deer")
    make_detection(db, file_id=f_b.id, category="animal", confidence=0.9, label="fox")
    db.commit()

    def _labels(deployment_ids: list[str] | None) -> set[str]:
        resp = _export(client, project.id, "detections", deployment_ids=deployment_ids)
        assert resp.status_code == 200
        rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
        i = rows[0].index("classification_label")
        return {r[i] for r in rows[1:]}

    # Whole project (no scope): both detections.
    assert _labels(None) == {"deer", "fox"}
    # Scope to one deployment: only its detection.
    assert _labels([dep_a.id]) == {"deer"}
    assert _labels([dep_b.id]) == {"fox"}
    # Both: the union.
    assert _labels([dep_a.id, dep_b.id]) == {"deer", "fox"}

    # The deployments table scopes through its own query path too.
    dep_resp = _export(client, project.id, "deployments", deployment_ids=[dep_a.id])
    dep_rows = list(csv.reader(io.StringIO(dep_resp.content.decode("utf-8"))))
    dep_id_i = dep_rows[0].index("deployment_id")
    assert {r[dep_id_i] for r in dep_rows[1:]} == {dep_a.id}


def test_export_files_includes_empties(client, db):
    """The Files export lists every file once, including empties, which is
    where 'which files had no detections' lives (not faked into detections)."""
    project, _site, deployment = _build_simple_project(db, timezone="Europe/Amsterdam")
    f_animal = make_file(
        db,
        deployment_id=deployment.id,
        captured_at_local=datetime(2024, 6, 15, 9, 0, 0),
        observation_type="animal",
    )
    make_detection(db, file_id=f_animal.id, category="animal", confidence=0.9, label="deer")
    f_blank = make_file(
        db,
        deployment_id=deployment.id,
        captured_at_local=datetime(2024, 12, 15, 3, 0, 0),
        observation_type="blank",
    )
    db.commit()

    resp = _export(client, project.id, "files", "csv")
    assert resp.status_code == 200
    rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    headers = rows[0]
    assert headers[0] == "file_id"
    assert "observation_type" in headers
    assert "sequence_id" in headers
    assert "file_type" in headers
    fid_i = headers.index("file_id")
    cat_i = headers.index("observation_type")
    dt_i = headers.index("datetime")

    data = rows[1:]
    by_id = {r[fid_i]: r for r in data}
    # Every row is as wide as the header, for the populated and the blank
    # file alike. The block describing the deciding box is built by two
    # branches with hand-kept widths, and a short row does not raise: CSV
    # writes it happily and every column after the gap silently shifts left.
    assert all(len(r) == len(headers) for r in data)
    # Both files appear, exactly once each; the empty file's observation_type
    # is blank.
    assert set(by_id) == {f_animal.id, f_blank.id}
    assert by_id[f_blank.id][cat_i] == "blank"
    assert by_id[f_animal.id][cat_i] == "animal"
    # DST-correct per-file offset (datetime lives on the files table now).
    assert by_id[f_animal.id][dt_i].endswith("+02:00")
    assert by_id[f_blank.id][dt_i].endswith("+01:00")


def test_files_export_camera_columns_come_from_stored_exif(client, db):
    """The four camera columns sit directly after datetime and read the EXIF
    block stored at analysis time (File.exif_data). A file without one, a
    video, an old analysis, or a camera that writes no such tags, reads
    four blanks."""
    project, _site, deployment = _build_simple_project(db)
    # NUL padding and trailing spaces are what real files carry: EXIF ASCII
    # fields are fixed-length, and the detector's reader keeps the padding
    # ('HC500 HYPERFIRE\x00\x00\x00\x00', 'Reconyx  ' — observed in the
    # example-data test images). Bare NULs in a cell crash openpyxl.
    f_exif = make_file(
        db,
        deployment_id=deployment.id,
        observation_type="blank",
        exif_data={
            "DateTimeOriginal": "2024:06:15 09:00:00",
            "Make": "RECONYX ",
            "Model": "HC600 HYPERFIRE\x00\x00\x00\x00",
            "AmbientTemperature": "23.65",
            "BodySerialNumber": "H600FF01234567",
        },
    )
    # A Make that is nothing but padding reads blank, not garbage.
    f_nul = make_file(
        db,
        deployment_id=deployment.id,
        observation_type="blank",
        exif_data={"Make": "\x00\x00\x00\x00\x00\x00\x00"},
    )
    # Only the date, the shape every pre-change analysis stored.
    f_dated = make_file(
        db,
        deployment_id=deployment.id,
        observation_type="blank",
        exif_data={"DateTimeOriginal": "2024:06:15 09:00:00"},
    )
    f_bare = make_file(db, deployment_id=deployment.id, observation_type="blank")
    # Below zero stays a number: no formula escape in front of the minus.
    f_cold = make_file(
        db,
        deployment_id=deployment.id,
        observation_type="blank",
        exif_data={"AmbientTemperature": "-3.5"},
    )
    db.commit()

    headers, by_id = _files_rows(client, project.id)
    dt_i = headers.index("datetime")
    assert headers[dt_i : dt_i + 7] == [
        "datetime",
        "image_width",
        "image_height",
        "camera_make",
        "camera_model",
        "ambient_temperature",
        "camera_serial",
    ]
    cam_i = headers.index("camera_make")

    def camera_cells(row: list[str]) -> list[str]:
        return row[cam_i : cam_i + 4]

    assert camera_cells(by_id[f_exif.id]) == [
        "RECONYX",
        "HC600 HYPERFIRE",
        "23.65",
        "H600FF01234567",
    ]
    assert camera_cells(by_id[f_nul.id]) == ["", "", "", ""]
    assert camera_cells(by_id[f_dated.id]) == ["", "", "", ""]
    assert camera_cells(by_id[f_bare.id]) == ["", "", "", ""]
    assert camera_cells(by_id[f_cold.id]) == ["", "", "-3.5", ""]


def test_temperature_cell_is_a_number_only_when_it_is_one():
    """A number is written as one; "nan" (a camera's unset 0/0) and other
    text stay text."""
    from app.api.crud.export import _number_or_text

    assert _number_or_text("-3") == -3
    assert _number_or_text("14.0") == 14.0
    assert _number_or_text("nan") == "nan"
    assert _number_or_text("inf") == "inf"
    assert _number_or_text("-3 C") == "-3 C"
    assert _number_or_text("") == ""


# ---------------------------------------------------------------------------
# The one label a file gets
#
# observation_type plus the species block beside it all describe the SAME box:
# the file's strongest passing detection. These tests pin that they never come
# from different boxes.
# ---------------------------------------------------------------------------


def _files_rows(client, project_id: str):
    """`(headers, {file_id: row})` for the Files CSV export."""
    resp = _export(client, project_id, "files", "csv")
    assert resp.status_code == 200, resp.text
    rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    headers = rows[0]
    fid_i = headers.index("file_id")
    return headers, {r[fid_i]: r for r in rows[1:]}


_RANK_COLUMNS = (
    "taxon_class",
    "taxon_order",
    "taxon_family",
    "taxon_genus",
    "taxon_species",
)


def _species(headers: list[str], row: list[str]) -> list[str]:
    """The label and the two display names of a Files row. The ranks are
    checked by _ranks, so the common assertions stay readable."""
    return [
        row[headers.index(name)]
        for name in ("classification_label", "scientific_name", "common_name")
    ]


def _ranks(headers: list[str], row: list[str]) -> list[str]:
    """The five formal ranks of a Files row, broad to specific."""
    return [row[headers.index(name)] for name in _RANK_COLUMNS]


def _confidences(headers: list[str], row: list[str]) -> list[str]:
    """`[detection_confidence, classification_confidence]` of a Files row."""
    return [
        row[headers.index(name)]
        for name in ("detection_confidence", "classification_confidence")
    ]


def test_files_export_names_the_strongest_detections_species(client, db):
    """The Files table answers "what is this file" on its own: the category of
    the strongest box, then that same box's species, ranks and display names."""
    project, _site, deployment = _build_simple_project(db)
    taxonomy = LabelTaxonomy(
        classification_model_id="",
        project_id=project.id,
        name="red fox",
        level="species",
        taxon_class="mammalia",
        taxon_order="carnivora",
        taxon_family="canidae",
        taxon_genus="vulpes",
        taxon_species="vulpes",
    )
    db.add(taxonomy)
    db.flush()
    f = make_file(db, deployment_id=deployment.id, observation_type="animal")
    make_detection(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.9,
        label="red fox",
        label_confidence=0.81,
        label_taxonomy_id=taxonomy.id,
        scientific_name="Vulpes vulpes",
        common_name="Red fox",
    )
    db.commit()

    headers, by_id = _files_rows(client, project.id)
    # Every score sits directly after what it scores, the way detections.csv
    # lays these two out. Pinning the pairing rather than mere contiguity:
    # a bare confidence eight columns from its subject is unreadable, and
    # two of them side by side are indistinguishable.
    obs_i = headers.index("observation_type")
    assert headers[obs_i : obs_i + 12] == [
        "observation_type",
        "detection_confidence",
        "classification_label",
        "classification_confidence",
        "taxon_class",
        "taxon_order",
        "taxon_family",
        "taxon_genus",
        "taxon_species",
        "taxon_variant",
        "scientific_name",
        "common_name",
    ]
    assert headers[0] == "file_id"
    assert _species(headers, by_id[f.id]) == ["red fox", "Vulpes vulpes", "Red fox"]
    assert _confidences(headers, by_id[f.id]) == ["0.9", "0.81"]
    assert _ranks(headers, by_id[f.id]) == [
        "mammalia",
        "carnivora",
        "canidae",
        "vulpes",
        "vulpes",
    ]


def test_files_export_ranks_say_which_rank_the_label_is(client, db):
    """Taxonomic rollup puts species, families and orders in one label column,
    so "rodentia" and "porcupine" sit side by side. The ranks are the only
    thing that says which is which; without them, grouping by the label
    silently merges an order with the species inside it."""
    project, _site, deployment = _build_simple_project(db)
    order_level = LabelTaxonomy(
        classification_model_id="",
        project_id=project.id,
        name="rodentia",
        level="order",
        taxon_class="mammalia",
        taxon_order="rodentia",
    )
    db.add(order_level)
    db.flush()
    f = make_file(db, deployment_id=deployment.id, observation_type="animal")
    make_detection(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.9,
        label="rodentia",
        label_taxonomy_id=order_level.id,
        scientific_name="Rodentia",
        common_name="Rodentia",
    )
    db.commit()

    headers, by_id = _files_rows(client, project.id)
    # Filled down to order, empty below it: this label is not a species.
    assert _ranks(headers, by_id[f.id]) == ["mammalia", "rodentia", "", "", ""]


def test_files_export_confidences_come_from_the_deciding_box(client, db):
    """Both numbers must be the winning box's own, not a maximum taken over
    the file and not each other.

    Every value is rank-inverted so each plausible wrong source yields a
    different number. The winner has neither the highest detector score nor
    the highest label score, and its own two scores run opposite ways, so a
    max over the file, a read off the best-labelled box, or the two columns
    swapped all produce something visibly wrong."""
    project, _site, deployment = _build_simple_project(db)
    f = make_file(db, deployment_id=deployment.id, observation_type="animal")
    # Wins on the verified tier alone.
    make_detection(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.80,
        verified=True,
        label="red fox",
        label_confidence=0.11,
        scientific_name="Vulpes vulpes",
        common_name="Red fox",
    )
    # Higher on both scores, but unverified.
    make_detection(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.99,
        label="deer",
        label_confidence=0.98,
        scientific_name="Cervidae",
        common_name="Deer",
    )
    make_detection(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.60,
        label="badger",
        label_confidence=0.55,
        scientific_name="Meles meles",
        common_name="Badger",
    )
    db.commit()

    headers, by_id = _files_rows(client, project.id)
    row = by_id[f.id]
    assert _species(headers, row) == ["red fox", "Vulpes vulpes", "Red fox"]
    assert _confidences(headers, row) == ["0.8", "0.11"]
    # Nothing from the decoy leaked into a column this test does not name.
    assert "0.99" not in row
    assert "0.98" not in row
    assert "deer" not in row


def test_files_export_does_not_take_the_best_label_off_a_weaker_box(client, db):
    """The camouflage regression, and the reason this column is defined the way
    it is. A clip of a person inspecting a camera produced person boxes at 0.65
    to 0.95 plus one false-positive animal box the classifier called chimpanzee
    at 29%. Reporting the best *label* labels that file a chimpanzee; reporting
    the strongest *box* calls it a person, which is what the picture shows."""
    project, _site, deployment = _build_simple_project(db)
    # Give the false positive a full taxonomy, so the assertions below prove
    # the ranks were not taken from it rather than merely finding it empty.
    ape = LabelTaxonomy(
        classification_model_id="",
        project_id=project.id,
        name="chimpanzee",
        level="species",
        taxon_class="mammalia",
        taxon_order="primates",
        taxon_family="hominidae",
        taxon_genus="pan",
        taxon_species="troglodytes",
    )
    db.add(ape)
    db.flush()
    f = make_file(db, deployment_id=deployment.id, observation_type="person")
    make_detection(
        db,
        file_id=f.id,
        category="person",
        confidence=0.95,
        scientific_name="Person",
        common_name="Person",
    )
    make_detection(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.677,
        label="chimpanzee",
        label_taxonomy_id=ape.id,
        scientific_name="Pan troglodytes",
        common_name="Chimpanzee",
    )
    db.commit()

    headers, by_id = _files_rows(client, project.id)
    assert _species(headers, by_id[f.id]) == ["", "Person", "Person"]
    # The chimpanzee's taxonomy must not leak in either: the ranks describe
    # the winning box, which is a person and has none.
    assert _ranks(headers, by_id[f.id]) == ["", "", "", "", ""]
    assert "chimpanzee" not in by_id[f.id]
    assert "primates" not in by_id[f.id]


def test_files_export_species_are_blank_when_no_box_passes(client, db):
    """No trusted box means there is nothing to name. observation_type already
    carries "blank"; inventing a name here would put a file state into a
    species column and break the join to detections.csv."""
    project, _site, deployment = _build_simple_project(db)
    f_empty = make_file(db, deployment_id=deployment.id, observation_type="blank")
    f_weak = make_file(db, deployment_id=deployment.id, observation_type="blank")
    make_detection(
        db,
        file_id=f_weak.id,
        category="animal",
        confidence=0.2,
        label="deer",
        scientific_name="Cervidae",
        common_name="Deer",
    )
    db.commit()

    headers, by_id = _files_rows(client, project.id)
    for file_id in (f_empty.id, f_weak.id):
        assert _species(headers, by_id[file_id]) == ["", "", ""]
        assert _ranks(headers, by_id[file_id]) == ["", "", "", "", ""]
        # Blank, never "0": a zero would read as a real measurement of zero
        # and would survive a `< x` filter.
        assert _confidences(headers, by_id[file_id]) == ["", ""]
        assert by_id[file_id][headers.index("observation_type")] == "blank"


def test_files_export_follows_the_verified_box(client, db):
    """A human looked at the fox box, so it outranks a model that is merely
    more confident about a deer. Same ordering the folder tree uses."""
    project, _site, deployment = _build_simple_project(db)
    f = make_file(db, deployment_id=deployment.id, observation_type="animal")
    make_detection(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.99,
        label="deer",
        scientific_name="Cervidae",
        common_name="Deer",
    )
    make_detection(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.30,
        verified=True,
        label="red fox",
        scientific_name="Vulpes vulpes",
        common_name="Red fox",
    )
    db.commit()

    headers, by_id = _files_rows(client, project.id)
    assert _species(headers, by_id[f.id]) == ["red fox", "Vulpes vulpes", "Red fox"]


def test_video_exports_describe_only_the_cards(client, db):
    """One row stands for one video, so it describes the cards of that
    video. Here the strongest box overall is a deer on frame 7 with no
    track, so no card; the person on frame 3 is a card. The row reports
    the person, and the deer is absent from the detections table too,
    because a box without a card cannot be seen, filtered to or
    relabelled. It survives in addaxai-recognitions.json, which is the
    complete record."""
    project, _site, deployment = _build_simple_project(db)
    f = make_file(
        db,
        deployment_id=deployment.id,
        file_type="video",
        file_format="mp4",
        best_frame_number=3,
        observation_type="person",
    )
    make_detection(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.9,
        frame_number=7,
        label="deer",
        scientific_name="Cervidae",
        common_name="Deer",
    )
    make_video_box(
        db,
        file_id=f.id,
        category="person",
        confidence=0.6,
        frame_number=3,
        scientific_name="Person",
        common_name="Person",
    )
    db.commit()

    headers, by_id = _files_rows(client, project.id)
    assert _species(headers, by_id[f.id]) == ["", "Person", "Person"]
    # 0.6 is the person card, not the 0.9 untracked deer on frame 7, so
    # the confidence respects visible_detections and not only the strongest
    # box overall. Empty label score: a person carries no species.
    assert _confidences(headers, by_id[f.id]) == ["0.6", ""]

    # The per-box grain agrees: the untracked deer is not offered as a
    # species the user could go and correct, because there is no card
    # for it anywhere in the app. Only the person card is.
    resp = _export(client, project.id, "detections", "csv")
    det_rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    det_headers = det_rows[0]
    frames = {
        r[det_headers.index("frame_number")]
        for r in det_rows[1:]
        if r[det_headers.index("file_id")] == f.id
    }
    assert frames == {"3"}
    labels = {
        r[det_headers.index("classification_label")]
        for r in det_rows[1:]
        if r[det_headers.index("file_id")] == f.id
    }
    assert "deer" not in labels


def test_files_export_video_with_empty_best_frame_reads_blank(client, db):
    """A video whose best frame holds nothing above the threshold reports
    blank, even though a confident box exists on another frame. That box has
    no card in the Labels grid, no MaxN count and no crop, so blank is the
    truthful summary of what the user can see and act on. No fallback to the
    other frames: that would be a second rule firing only sometimes."""
    project, _site, deployment = _build_simple_project(db)
    f = make_file(
        db,
        deployment_id=deployment.id,
        file_type="video",
        file_format="mp4",
        best_frame_number=3,
        observation_type="blank",
    )
    make_detection(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.9,
        frame_number=7,
        label="deer",
        scientific_name="Cervidae",
        common_name="Deer",
    )
    db.commit()

    headers, by_id = _files_rows(client, project.id)
    assert _species(headers, by_id[f.id]) == ["", "", ""]
    assert _ranks(headers, by_id[f.id]) == ["", "", "", "", ""]


def test_files_export_card_passes_on_any_frame(client, db):
    """A card is visible on its track's representative frame, wherever
    that is. The cover frame is only the clip's picture: a box on it
    with no track is visible nowhere, while the fox card on frame 7
    stands for the clip."""
    project, _site, deployment = _build_simple_project(db)
    f = make_file(
        db,
        deployment_id=deployment.id,
        file_type="video",
        file_format="mp4",
        best_frame_number=3,
        observation_type="animal",
    )
    make_video_box(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.30,
        frame_number=7,
        verified=True,
        label="red fox",
        scientific_name="Vulpes vulpes",
        common_name="Red fox",
    )
    # On the cover frame, but untracked: no card.
    make_detection(
        db,
        file_id=f.id,
        category="person",
        confidence=0.6,
        frame_number=3,
        scientific_name="Person",
        common_name="Person",
    )
    db.commit()

    headers, by_id = _files_rows(client, project.id)
    assert _species(headers, by_id[f.id]) == ["red fox", "Vulpes vulpes", "Red fox"]


def test_files_export_species_follow_the_export_scope(client, db):
    """excluded_classes drops boxes from the export, but File.observation_type
    is a stored column derived without exclusions, so the two can describe
    different boxes when the exclusion list changed after analysis and nothing
    reprocessed. That is deliberate: re-deriving observation_type here would
    silently change a shipped column and make the export disagree with the app.
    The species columns keep the more useful promise instead, that a non-empty
    value always resolves to a row in detections.csv under the same file_id."""
    project, _site, deployment = _build_simple_project(db)
    project.excluded_classes = ["dog"]
    f = make_file(db, deployment_id=deployment.id, observation_type="animal")
    make_detection(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.95,
        label="dog",
        scientific_name="Canis familiaris",
        common_name="Dog",
    )
    make_detection(
        db,
        file_id=f.id,
        category="person",
        confidence=0.6,
        scientific_name="Person",
        common_name="Person",
    )
    db.commit()

    headers, by_id = _files_rows(client, project.id)
    assert by_id[f.id][headers.index("observation_type")] == "animal"
    assert _species(headers, by_id[f.id]) == ["", "Person", "Person"]


def test_sequence_id_is_blank_when_a_file_has_no_sequence(client, db):
    """`sequence_id` must never stand in a file id for a missing sequence: a
    consumer joining files.csv to counts.csv on sequence_id would match
    nothing and never know why. Blank says "no sequence", which is true.

    In practice every image / video is clustered into exactly one sequence
    (date-less files become singleton sequences), so this only fires when
    sequences have not been generated yet.
    """
    project, _site, deployment = _build_simple_project(db)
    f_no_sequence = make_file(
        db,
        deployment_id=deployment.id,
        captured_at_local=datetime(2024, 6, 1, 12, 0, 0),
        observation_type="animal",
    )
    db.commit()

    resp = _export(client, project.id, "files", "csv")
    assert resp.status_code == 200
    rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    headers = rows[0]
    fid_i = headers.index("file_id")
    eid_i = headers.index("sequence_id")

    row = next(r for r in rows[1:] if r[fid_i] == f_no_sequence.id)
    assert row[eid_i] == ""
    assert row[eid_i] != f_no_sequence.id


def test_detections_sequence_id_is_blank_when_a_file_has_no_sequence(client, db):
    """Same contract as the files export: the detections table must not
    stand a file id in for a missing sequence either."""
    project, _site, deployment = _build_simple_project(db)
    f_no_sequence = make_file(
        db,
        deployment_id=deployment.id,
        captured_at_local=datetime(2024, 6, 1, 12, 0, 0),
        observation_type="animal",
    )
    make_detection(db, file_id=f_no_sequence.id, confidence=0.9)
    db.commit()

    resp = _export(client, project.id, "detections", "csv")
    assert resp.status_code == 200
    rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    headers = rows[0]
    fid_i = headers.index("file_id")
    eid_i = headers.index("sequence_id")

    row = next(r for r in rows[1:] if r[fid_i] == f_no_sequence.id)
    assert row[eid_i] == ""
    assert row[eid_i] != f_no_sequence.id


def test_sequence_id_carries_the_real_sequence_id_when_clustered(client, db):
    """The other half of the contract: a clustered file reports its
    actual sequence id, in both the files and the detections table, so a
    join against counts.csv resolves."""
    project, _site, deployment = _build_simple_project(db)
    sequence = make_sequence_with_files(
        db,
        deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 1, 12, 0, 0),
    )
    clustered = (
        db.query(File).filter(File.deployment_id == deployment.id).one()
    )
    make_detection(db, file_id=clustered.id, confidence=0.9)
    db.commit()

    files_resp = _export(client, project.id, "files", "csv")
    files_rows = list(csv.reader(io.StringIO(files_resp.content.decode("utf-8"))))
    fh = files_rows[0]
    frow = next(
        r for r in files_rows[1:] if r[fh.index("file_id")] == clustered.id
    )
    assert frow[fh.index("sequence_id")] == sequence.id

    det_resp = _export(client, project.id, "detections")
    det_rows = list(csv.reader(io.StringIO(det_resp.content.decode("utf-8"))))
    dh = det_rows[0]
    drow = next(
        r for r in det_rows[1:] if r[dh.index("file_id")] == clustered.id
    )
    assert drow[dh.index("sequence_id")] == sequence.id


def test_export_detections_tsv_and_xlsx(client, db):
    project, _site, deployment = _build_simple_project(db)
    f = make_file(db, deployment_id=deployment.id)
    make_detection(db, file_id=f.id, category="animal", confidence=0.8, label="fox")
    db.commit()

    resp_tsv = _export(client, project.id, "detections", "tsv")
    assert resp_tsv.status_code == 200
    tsv_rows = list(csv.reader(io.StringIO(resp_tsv.content.decode("utf-8")), delimiter="\t"))
    assert tsv_rows[0][0] == "detection_id"
    assert any("fox" in r for r in tsv_rows[1:])

    resp_xlsx = _export(client, project.id, "detections", "xlsx")
    assert resp_xlsx.status_code == 200
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(resp_xlsx.content))
    ws = wb["Detections"]
    assert ws.title == "Detections"
    sheet_rows = list(ws.iter_rows(values_only=True))
    assert sheet_rows[0][0] == "detection_id"
    assert any(
        isinstance(v, str) and "fox" in v
        for row in sheet_rows[1:]
        for v in row
    )


def test_export_detections_respects_threshold_and_verified_override(client, db):
    project, _site, deployment = _build_simple_project(db, counting_threshold=0.5)
    f = make_file(db, deployment_id=deployment.id)
    # Below threshold, unverified → excluded.
    make_detection(db, file_id=f.id, category="animal", confidence=0.3, label="fox")
    # Below threshold, verified → included via override.
    make_detection(
        db, file_id=f.id, category="animal", confidence=0.2, label="deer", verified=True
    )
    # Above threshold → included.
    make_detection(db, file_id=f.id, category="animal", confidence=0.8, label="bear")
    db.commit()

    resp = _export(client, project.id, "detections", "csv")
    text = resp.content.decode("utf-8")
    assert "deer" in text
    assert "bear" in text
    assert "fox" not in text


def test_export_detections_respects_excluded_classes(client, db):
    project = make_project(db, timezone="UTC", excluded_classes=["domestic_cat"])
    site = make_site(db, project_id=project.id)
    deployment = make_deployment(db, site_id=site.id)
    f = make_file(db, deployment_id=deployment.id)
    make_detection(db, file_id=f.id, category="animal", confidence=0.9, label="domestic_cat")
    make_detection(db, file_id=f.id, category="animal", confidence=0.9, label="fox")
    db.commit()

    resp = _export(client, project.id, "detections", "csv")
    text = resp.content.decode("utf-8")
    assert "fox" in text
    assert "domestic_cat" not in text


def test_export_detections_verified_survives_excluded_classes(client, db):
    # A human relabel to an excluded species (possible when the species
    # selection hid the true class from the classifier) must not be
    # dropped from the export: verified outranks the exclusion config.
    project = make_project(db, timezone="UTC", excluded_classes=["bird"])
    site = make_site(db, project_id=project.id)
    deployment = make_deployment(db, site_id=site.id)
    f = make_file(db, deployment_id=deployment.id)
    make_detection(db, file_id=f.id, category="animal", confidence=0.9, label="coyote")
    # AI said coyote, human verified it as bird.
    make_detection(
        db, file_id=f.id, category="animal", confidence=0.9, label="bird", verified=True
    )
    # Excluded and unverified → still dropped.
    make_detection(db, file_id=f.id, category="animal", confidence=0.9, label="bird")
    db.commit()

    resp = _export(client, project.id, "detections", "csv")
    rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    labels = [r[rows[0].index("classification_label")] for r in rows[1:]]
    assert "coyote" in labels
    assert labels.count("bird") == 1


def test_export_detections_project_not_found(client):
    resp = _export(client, "does-not-exist", "detections", "csv")
    assert resp.status_code == 404


def test_export_observations_sequence_level(client, db):
    """Event-level Observations: one row per species per sequence with the
    effective (human-confirmed, else AI) count."""
    from app.api.crud.sequence_observation import (
        calculate_max_n_for_sequence,
        set_human_count,
    )

    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    ev = make_sequence_with_files(
        db,
        deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    # Two deer on the same frame → AI MaxN of 2 for the sequence.
    make_detection(db, file_id=ev.files[0].id, category="animal", confidence=0.9, label="deer")
    make_detection(db, file_id=ev.files[0].id, category="animal", confidence=0.8, label="deer")
    obs = calculate_max_n_for_sequence(db, ev.id, project.counting_threshold)
    # The rows above are still pending; `set_human_count` looks its row up
    # by id in SQL and silently returns None when it is not there yet.
    db.flush()
    # Human bumps the deer count above the per-frame max.
    set_human_count(db, obs[0].id, 5)
    db.commit()

    resp = _export(client, project.id, "observations", "csv")
    assert resp.status_code == 200
    rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    headers = rows[0]
    assert headers[0] == "sequence_id"
    assert "count" in headers
    assert "is_confirmed" in headers
    assert "classification_label" in headers
    count_i = headers.index("count")
    label_i = headers.index("classification_label")

    data = rows[1:]
    deer = [r for r in data if r[label_i] == "deer"]
    # One event-level row for deer, carrying the human count (5), not 2.
    assert len(deer) == 1
    assert deer[0][count_i] == "5"


def test_export_observations_project_not_found(client):
    resp = _export(client, "does-not-exist", "observations", "csv")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# The context block: where and when a row came from
#
# Counts, detections and files repeat the site, the deployment and the
# sequence on every row, in the same columns and the same order, so a person
# reading one table in Excel needs no join. The ids stay for those who do.
# ---------------------------------------------------------------------------


def _csv_table(
    client, project_id: str, table: str
) -> tuple[list[str], list[dict[str, str]]]:
    """One export table as dicts keyed by header. ``strict`` makes a row
    that is narrower or wider than the header fail here rather than shift
    silently."""
    resp = _export(client, project_id, table)
    assert resp.status_code == 200
    rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    headers = rows[0]
    return headers, [dict(zip(headers, r, strict=True)) for r in rows[1:]]


_CONTEXT_HEADERS = [
    "site_name", "latitude", "longitude", "site_tags",
    "deployment_id", "deployment_start", "deployment_end", "deployment_tags",
]


def test_every_table_carries_the_site_and_deployment_on_each_row(client, db):
    from app.api.crud.sequence_observation import calculate_max_n_for_sequence

    project, site, deployment = _build_simple_project(db, timezone="Europe/Amsterdam")
    site.tags = {"tenure": "park"}
    deployment.tags = {"camera": "A1", "bait": "none"}
    ev = make_sequence_with_files(
        db,
        deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    make_detection(db, file_id=ev.files[0].id, category="animal", confidence=0.9, label="deer")
    calculate_max_n_for_sequence(db, ev.id, project.counting_threshold)
    db.commit()

    expected = {
        "site_name": "alpha",
        "latitude": "52.1",
        "longitude": "5.1",
        "site_tags": "tenure:park",
        "deployment_id": deployment.id,
        "deployment_start": "2024-06-01",
        "deployment_end": "2024-06-10",
        "deployment_tags": "camera:A1 | bait:none",
    }
    for table, own_id in (
        ("observations", "sequence_id"),
        ("detections", "detection_id"),
        ("files", "file_id"),
    ):
        headers, rows = _csv_table(client, project.id, table)
        # The row's own id first, then the block, in this order.
        assert headers[: 1 + len(_CONTEXT_HEADERS)] == [own_id, *_CONTEXT_HEADERS], table
        assert len(rows) == 1, table
        assert {k: rows[0][k] for k in expected} == expected, table
        assert rows[0]["sequence_id"] == ev.id, table
        # Sequence times carry the per-row DST offset like every other datetime.
        assert rows[0]["sequence_start"].endswith("+02:00"), table
        assert rows[0]["sequence_end"].endswith("+02:00"), table


def test_context_block_is_blank_for_a_deployment_without_a_site(client, db):
    """No site means blank site cells, never a crash and never a stand-in;
    the deployment part still fills in."""
    project = make_project(db)
    deployment = make_deployment(
        db, project_id=project.id, start_date_local=date(2024, 6, 1)
    )
    make_file(db, deployment_id=deployment.id)
    db.commit()

    _headers, rows = _csv_table(client, project.id, "files")
    assert len(rows) == 1
    site_cells = [rows[0][k] for k in ("site_name", "latitude", "longitude", "site_tags")]
    assert site_cells == ["", "", "", ""]
    assert rows[0]["deployment_id"] == deployment.id
    assert rows[0]["deployment_start"] == "2024-06-01"
    assert rows[0]["deployment_end"] == ""
    assert rows[0]["sequence_id"] == ""
    assert rows[0]["sequence_start"] == ""


def test_counts_export_keeps_the_ai_count_next_to_the_human_count(client, db):
    """``count`` is what the app shows (the human's number if set, else the
    AI's); the two it is made of sit beside it, so an export taken after
    review still tells the AI's number from the person's. ``trap_nights``
    repeats the Deployments table, so count per trap night is one formula
    on the row."""
    from app.api.crud.sequence_observation import (
        calculate_max_n_for_sequence,
        set_human_count,
    )

    project, _site, deployment = _build_simple_project(db)
    ev = make_sequence_with_files(
        db,
        deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    make_detection(db, file_id=ev.files[0].id, category="animal", confidence=0.9, label="deer")
    make_detection(db, file_id=ev.files[0].id, category="animal", confidence=0.8, label="deer")
    ev2 = make_sequence_with_files(
        db,
        deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 16, 9, 0, 0),
    )
    make_detection(db, file_id=ev2.files[0].id, category="animal", confidence=0.9, label="fox")
    obs = calculate_max_n_for_sequence(db, ev.id, project.counting_threshold)
    calculate_max_n_for_sequence(db, ev2.id, project.counting_threshold)
    db.flush()
    set_human_count(db, obs[0].id, 5)
    db.commit()

    _headers, rows = _csv_table(client, project.id, "observations")
    by_label = {r["classification_label"]: r for r in rows}
    deer, fox = by_label["deer"], by_label["fox"]
    assert (deer["count"], deer["ai_count"], deer["human_count"]) == ("5", "2", "5")
    assert (fox["count"], fox["ai_count"], fox["human_count"]) == ("1", "1", "")

    _dep_headers, dep_rows = _csv_table(client, project.id, "deployments")
    assert deer["trap_nights"].isdigit()
    assert deer["trap_nights"] == dep_rows[0]["trap_nights"]


def test_detections_export_carries_the_file_size_and_time(client, db):
    """Boxes are fractions of the image, so the row carries the pixel size
    that turns them into pixels, and the capture time, without a join to
    files.csv. The size is blank, never 0, when it was not recorded."""
    project, _site, deployment = _build_simple_project(db, timezone="Europe/Amsterdam")
    sized = make_file(
        db,
        deployment_id=deployment.id,
        captured_at_local=datetime(2024, 6, 15, 9, 0, 0),
        width_px=4000,
        height_px=3000,
    )
    unsized = make_file(
        db,
        deployment_id=deployment.id,
        captured_at_local=datetime(2024, 12, 15, 9, 0, 0),
    )
    for f in (sized, unsized):
        make_detection(db, file_id=f.id, label="deer")
    db.commit()

    _headers, rows = _csv_table(client, project.id, "detections")
    by_file = {r["file_id"]: r for r in rows}
    assert (by_file[sized.id]["image_width"], by_file[sized.id]["image_height"]) == (
        "4000", "3000",
    )
    assert (by_file[unsized.id]["image_width"], by_file[unsized.id]["image_height"]) == (
        "", "",
    )
    assert by_file[sized.id]["datetime"].startswith("2024-06-15T09:00:00")
    assert by_file[sized.id]["datetime"].endswith("+02:00")
    assert by_file[unsized.id]["datetime"].endswith("+01:00")
    # The absolute path stays on files.csv only: repeated per box it nearly
    # doubled this table for a value relative_path already gives.
    assert "absolute_path" not in by_file[sized.id]
    _headers, files = _csv_table(client, project.id, "files")
    assert {f["file_id"]: f["absolute_path"] for f in files}[sized.id] == sized.file_path


def test_exports_write_the_scientific_name_in_full(client, db):
    """The app shows "V. vulpes"; the tables write "Vulpes vulpes". A table
    is read away from the app, where the abbreviation is ambiguous and
    fails name matching. Rows that were never abbreviated (a rollup to
    family, a custom label) keep their stored name, and a variant keeps
    its qualifier."""
    from app.api.crud.sequence_observation import calculate_max_n_for_sequence

    project, _site, deployment = _build_simple_project(db)

    def _row(**kw) -> LabelTaxonomy:
        row = LabelTaxonomy(
            id=str(uuid.uuid4()), classification_model_id="TEST-MODEL", **kw
        )
        db.add(row)
        db.flush()
        return row

    fox = _row(
        name="red fox", level="species", taxon_class="mammalia",
        taxon_order="carnivora", taxon_family="canidae", taxon_genus="vulpes",
        taxon_species="vulpes", common_name="Red fox", scientific_name="V. vulpes",
    )
    canids = _row(
        name="canidae", level="family", taxon_class="mammalia",
        taxon_order="carnivora", taxon_family="canidae",
        common_name="Canidae", scientific_name="Canidae",
    )
    cub = _row(
        name="red fox juvenile", level="variant", taxon_class="mammalia",
        taxon_order="carnivora", taxon_family="canidae", taxon_genus="vulpes",
        taxon_species="vulpes", taxon_variant="juvenile",
        common_name="Red fox juvenile", scientific_name="V. vulpes (juvenile)",
    )
    for day, taxonomy in enumerate((fox, canids, cub), start=1):
        ev = make_sequence_with_files(
            db,
            deployment_id=deployment.id,
            sequence_start_local=datetime(2024, 6, day, 9, 0, 0),
        )
        make_detection(
            db,
            file_id=ev.files[0].id,
            label=taxonomy.name,
            scientific_name=taxonomy.scientific_name,
            common_name=taxonomy.common_name,
            label_taxonomy_id=taxonomy.id,
        )
        calculate_max_n_for_sequence(db, ev.id, project.counting_threshold)
    db.commit()

    expected = {
        "red fox": "Vulpes vulpes",
        "canidae": "Canidae",
        "red fox juvenile": "Vulpes vulpes (juvenile)",
    }
    for table in ("detections", "files", "observations", "summary"):
        _headers, rows = _csv_table(client, project.id, table)
        assert {r["classification_label"]: r["scientific_name"] for r in rows} == expected, table


def test_export_spreadsheet_is_multi_sheet_workbook(client, db):
    """The combined Spreadsheet export is one XLSX with Summary, Counts,
    Detections, Files and Deployments sheets.

    Order is asserted, not just membership: a workbook opens on its first
    sheet, so that sheet is what a user takes the file to contain. Summary
    leads because "which species, how many" is what the file is opened
    for; Counts follows as the analysis-ready table the docs send people
    to."""
    from openpyxl import load_workbook

    from app.api.crud.sequence_observation import calculate_max_n_for_sequence

    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    ev = make_sequence_with_files(
        db,
        deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    make_detection(db, file_id=ev.files[0].id, category="animal", confidence=0.9, label="deer")
    calculate_max_n_for_sequence(db, ev.id, project.counting_threshold)
    db.commit()

    resp = _export(client, project.id, "spreadsheet", "xlsx")
    assert resp.status_code == 200

    wb = load_workbook(io.BytesIO(resp.content))
    assert wb.sheetnames == [
        "Summary", "Counts", "Detections", "Files", "Deployments",
    ]
    deployments = list(wb["Deployments"].iter_rows(values_only=True))
    files = list(wb["Files"].iter_rows(values_only=True))
    det = list(wb["Detections"].iter_rows(values_only=True))
    counts = list(wb["Counts"].iter_rows(values_only=True))
    summary = list(wb["Summary"].iter_rows(values_only=True))
    assert deployments[0][0] == "deployment_id"
    assert files[0][0] == "file_id"
    assert det[0][0] == "detection_id"
    assert counts[0][0] == "sequence_id"
    assert summary[0][0] == "detection_category"
    # The deer appears as a detection row, an event-level count row and a
    # summary row.
    assert any("deer" in str(v) for row in det[1:] for v in row)
    assert any("deer" in str(v) for row in counts[1:] for v in row)
    assert any("deer" in str(v) for row in summary[1:] for v in row)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _summary_rows(
    client, project_id: str, deployment_ids: list[str] | None = None
) -> dict[tuple, dict]:
    """Summary table keyed by (detection_category, classification_label)."""
    resp = _export(client, project_id, "summary", deployment_ids=deployment_ids)
    assert resp.status_code == 200, resp.text
    rows = list(csv.DictReader(io.StringIO(resp.content.decode("utf-8"))))
    return {(r["detection_category"], r["classification_label"]): r for r in rows}


def _detection_rows(client, project_id: str) -> list[dict]:
    resp = _export(client, project_id, "detections", "csv")
    assert resp.status_code == 200, resp.text
    return list(csv.DictReader(io.StringIO(resp.content.decode("utf-8"))))


def test_summary_counts_images_videos_detections_sequences_individuals(client, db):
    """One row per species, and every count column counts one other table:
    n_detections the Detections rows, n_images / n_videos the files those
    rows sit on, n_events the sequences those files belong to, n_individuals
    the Counts table total."""
    from app.api.crud.sequence_observation import calculate_max_n_for_sequence

    project, _site, deployment = _build_simple_project(db)
    # Sequence A: two images, three deer boxes (two on one image).
    ev_a = make_sequence_with_files(
        db,
        deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 15, 9, 0, 0),
        files_verified=[False, False],
    )
    img_1, img_2 = ev_a.files
    make_detection(db, file_id=img_1.id, confidence=0.9, label="deer")
    make_detection(db, file_id=img_1.id, confidence=0.8, label="deer")
    make_detection(db, file_id=img_2.id, confidence=0.7, label="deer")
    calculate_max_n_for_sequence(db, ev_a.id, project.counting_threshold)
    # Sequence B: one video, one deer card.
    ev_b = make_sequence_with_files(
        db,
        deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 16, 9, 0, 0),
    )
    video = ev_b.files[0]
    video.file_type = "video"
    video.file_format = "mp4"
    video.best_frame_number = 3
    make_video_box(db, file_id=video.id, confidence=0.9, label="deer", frame_number=3)
    calculate_max_n_for_sequence(db, ev_b.id, project.counting_threshold)
    db.commit()

    deer = _summary_rows(client, project.id)[("animal", "deer")]
    assert deer["n_images"] == "2"
    assert deer["n_videos"] == "1"
    assert deer["n_detections"] == "4"
    assert deer["n_events"] == "2"
    # MaxN is the most deer in one file per sequence: 2 in sequence A, 1 in B.
    assert deer["n_individuals"] == "3"

    # The same number the Detections table shows for deer.
    det = _detection_rows(client, project.id)
    assert len([r for r in det if r["classification_label"] == "deer"]) == 4


def test_summary_person_vehicle_and_unclassified_animal_rows(client, db):
    """Boxes with no species get their own rows, blank label and ranks,
    named Person / Vehicle / Animal like the Files table. n_individuals
    still lines up, although the Counts table names those rows by their
    category instead of a blank label."""
    from app.api.crud.sequence_observation import calculate_max_n_for_sequence

    project, _site, deployment = _build_simple_project(db)
    ev = make_sequence_with_files(
        db,
        deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    f = ev.files[0]
    make_detection(db, file_id=f.id, category="person", confidence=0.9,
                   common_name="Person", scientific_name="Person")
    make_detection(db, file_id=f.id, category="vehicle", confidence=0.9,
                   common_name="Vehicle", scientific_name="Vehicle")
    make_detection(db, file_id=f.id, category="animal", confidence=0.9,
                   common_name="Animal", scientific_name="Animal")
    calculate_max_n_for_sequence(db, ev.id, project.counting_threshold)
    db.commit()

    rows = _summary_rows(client, project.id)
    assert set(rows) == {("person", ""), ("vehicle", ""), ("animal", "")}
    for key, name in ((("person", ""), "Person"), (("vehicle", ""), "Vehicle"),
                      (("animal", ""), "Animal")):
        row = rows[key]
        assert row["common_name"] == name
        assert row["taxon_class"] == ""
        assert row["n_detections"] == "1"
        assert row["n_individuals"] == "1"


def test_summary_folds_a_literal_animal_label_onto_the_unclassified_row(client, db):
    """A box labelled with the builtin ``animal`` label is an unclassified
    animal, same as a box with no label. The Counts table already keys both
    as ``animal`` (COALESCE(label, category)), so the Summary must too, or
    the individuals land on a row the detections are not on. Seen on a real
    project: 7 boxes labelled "animal", n_individuals 0."""
    from app.api.crud.sequence_observation import calculate_max_n_for_sequence

    project, _site, deployment = _build_simple_project(db)
    ev = make_sequence_with_files(
        db,
        deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 15, 9, 0, 0),
        files_verified=[False, False],
    )
    f_literal, f_null = ev.files
    # The literal label links to the builtin row, as
    # `link_detections_to_taxonomy` does in the app.
    from app.ml.taxonomy_db import ensure_builtin_labels

    animal_row = ensure_builtin_labels(db, ["animal"])["animal"]
    make_detection(db, file_id=f_literal.id, confidence=0.9, label="animal",
                   label_taxonomy_id=animal_row,
                   common_name="Animal", scientific_name="Animal")
    make_detection(db, file_id=f_null.id, confidence=0.9, label=None,
                   common_name="Animal", scientific_name="Animal")
    calculate_max_n_for_sequence(db, ev.id, project.counting_threshold)
    db.commit()

    rows = _summary_rows(client, project.id)
    assert set(rows) == {("animal", "")}
    assert rows[("animal", "")]["n_detections"] == "2"
    assert rows[("animal", "")]["n_images"] == "2"
    assert rows[("animal", "")]["n_individuals"] == "1"


def test_summary_skips_a_box_a_person_marked_false(client, db):
    """"Mark false" leaves the box in the Detections table as the record of
    what was rejected, but a rejected box was not found, so the Summary
    has no row for it. Same rule as the Counts table."""
    project, _site, deployment = _build_simple_project(db)
    f = make_file(db, deployment_id=deployment.id)
    make_detection(db, file_id=f.id, confidence=0.9, label="deer")
    make_detection(db, file_id=f.id, confidence=0.9, label="false detection",
                   verified=True, classification_method="human")
    db.commit()

    assert set(_summary_rows(client, project.id)) == {("animal", "deer")}
    det = _detection_rows(client, project.id)
    assert {r["classification_label"] for r in det} == {"deer", "false detection"}


def test_summary_respects_threshold_and_verified_override(client, db):
    project, _site, deployment = _build_simple_project(db, counting_threshold=0.5)
    f = make_file(db, deployment_id=deployment.id)
    make_detection(db, file_id=f.id, confidence=0.2, label="cat")
    make_detection(db, file_id=f.id, confidence=0.2, label="badger", verified=True)
    db.commit()

    rows = _summary_rows(client, project.id)
    assert set(rows) == {("animal", "badger")}


def test_summary_ignores_untracked_video_boxes(client, db):
    """An untracked box has no card, so it is not a species that was
    found, same rule as the Detections table."""
    project, _site, deployment = _build_simple_project(db)
    f = make_file(db, deployment_id=deployment.id, file_type="video",
                  file_format="mp4", best_frame_number=3)
    make_detection(db, file_id=f.id, confidence=0.9, label="deer", frame_number=7)
    make_video_box(db, file_id=f.id, category="person", confidence=0.6,
                   frame_number=3)
    db.commit()

    rows = _summary_rows(client, project.id)
    assert set(rows) == {("person", "")}
    assert rows[("person", "")]["n_videos"] == "1"
    assert rows[("person", "")]["n_images"] == "0"


def test_summary_scope_by_deployment(client, db):
    project, site, dep_a = _build_simple_project(db)
    dep_b = make_deployment(db, site_id=site.id)
    make_detection(db, file_id=make_file(db, deployment_id=dep_a.id).id, label="deer")
    make_detection(db, file_id=make_file(db, deployment_id=dep_b.id).id, label="fox")
    db.commit()

    assert set(_summary_rows(client, project.id)) == {
        ("animal", "deer"), ("animal", "fox"),
    }
    scoped = _summary_rows(client, project.id, [dep_b.id])
    assert set(scoped) == {("animal", "fox")}


def test_summary_skips_a_species_that_only_exists_in_the_counts_table(client, db):
    """A species added by hand on the Counts page has no detection, so it
    has no Summary row: the table follows the Detections table, and every
    row can be traced back to a box."""
    from app.models import SequenceObservation

    project, _site, deployment = _build_simple_project(db)
    ev = make_sequence_with_files(
        db,
        deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    make_detection(db, file_id=ev.files[0].id, confidence=0.9, label="deer")
    db.add(SequenceObservation(
        id=str(uuid.uuid4()), sequence_id=ev.id, label="wolf", category="animal",
        max_n=0, human_count=2,
    ))
    db.commit()

    rows = _summary_rows(client, project.id)
    assert set(rows) == {("animal", "deer")}
    # And the Counts table does carry the wolf, so the difference is real.
    resp = _export(client, project.id, "observations", "csv")
    assert "wolf" in resp.content.decode("utf-8")


def test_summary_sorted_by_n_detections_desc(client, db):
    project, _site, deployment = _build_simple_project(db)
    f = make_file(db, deployment_id=deployment.id)
    make_detection(db, file_id=f.id, label="fox")
    make_detection(db, file_id=f.id, label="deer")
    make_detection(db, file_id=f.id, label="deer")
    db.commit()

    rows = list(_summary_rows(client, project.id))
    assert rows == [("animal", "deer"), ("animal", "fox")]


def test_summary_endpoint_csv_and_xlsx(client, db):
    from openpyxl import load_workbook

    project, _site, deployment = _build_simple_project(db)
    make_detection(db, file_id=make_file(db, deployment_id=deployment.id).id,
                   label="deer")
    db.commit()

    resp = _export(client, project.id, "summary", "csv")
    headers = next(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    assert headers == [
        "detection_category", "classification_label",
        "taxon_class", "taxon_order", "taxon_family", "taxon_genus",
        "taxon_species", "taxon_variant", "scientific_name", "common_name",
        "n_images", "n_videos", "n_detections", "n_events", "n_individuals",
    ]

    resp = _export(client, project.id, "summary", "xlsx")
    assert resp.status_code == 200
    wb = load_workbook(io.BytesIO(resp.content))
    ws = list(wb["Summary"].iter_rows(values_only=True))
    assert ws[1][headers.index("classification_label")] == "deer"
    assert ws[1][headers.index("n_detections")] == 1

    assert _export(client, "does-not-exist", "summary").status_code == 404


# ---------------------------------------------------------------------------
# XLSX row limit
# ---------------------------------------------------------------------------


def test_xlsx_accepts_a_sheet_filled_to_the_row_limit(tmp_path):
    """The header counts as a row, so the last accepted workbook holds
    XLSX_MAX_ROWS - 1 data rows. Pinning the boundary from below is what
    stops a future off-by-one from refusing exports that fit. A small
    limit stands in for the real one: a million real rows would cost a
    gigabyte of XML for one assertion."""
    target = tmp_path / "fits.xlsx"
    with patch.object(export_formats, "XLSX_MAX_ROWS", 3):
        written = export_formats.write_xlsx_multi(
            [("Detections", ["n"], iter([[1], [2]]))], target
        )
    assert written == 2
    assert target.is_file()


def test_xlsx_refuses_one_row_past_the_limit_and_writes_nothing(tmp_path):
    """openpyxl does not check this itself: in write-only mode it accepts
    any number of rows and saves a file whose row indexes run past the
    cap, which Excel then refuses to open. Without this guard the user
    gets a corrupt file and no explanation. The rows are streamed, so the
    refusal comes while appending, and it must still leave no file."""
    target = tmp_path / "too-big.xlsx"
    with (
        patch.object(export_formats, "XLSX_MAX_ROWS", 3),
        pytest.raises(export_formats.XlsxRowLimitError) as excinfo,
    ):
        export_formats.write_xlsx_multi(
            [("Detections", ["n"], iter([[1], [2], [3]]))], target
        )

    assert not target.exists()
    message = str(excinfo.value)
    # The message is shown to the user verbatim, as the 422 detail and as
    # a folder-run module error, so it has to name the table, the limit
    # and the way out.
    assert "detections table" in message
    assert "CSV" in message


def test_xlsx_row_limit_is_reported_as_422_not_a_corrupt_download(client, db):
    """The export endpoints turn the refusal into a 422 whose detail is
    the message itself; the frontend surfaces a string detail verbatim."""
    project, _site, deployment = _build_simple_project(db)
    file = make_file(db, deployment_id=deployment.id)
    make_detection(db, file_id=file.id, category="animal", confidence=0.9, label="deer")
    db.commit()

    # One real detection, and a limit low enough that it exceeds it. Far
    # cheaper than materialising a million rows, and it exercises the
    # same path the real overflow takes.
    with patch.object(export_formats, "XLSX_MAX_ROWS", 1):
        resp = _export(client, project.id, "detections", "xlsx")
    assert resp.status_code == 422
    assert "CSV" in resp.json()["detail"]

    # CSV has no such limit, so the same data still comes out.
    resp = _export(client, project.id, "detections", "csv")
    assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Spatial
# ---------------------------------------------------------------------------


def test_export_spatial_geojson(client, db):
    project, site, deployment = _build_simple_project(db)
    taxonomy = LabelTaxonomy(
        id=str(uuid.uuid4()),
        classification_model_id="TEST-MODEL",
        name="fox",
        scientific_name="Vulpes vulpes",
        level="species",
        taxon_class="mammalia",
        taxon_order="carnivora",
        taxon_family="canidae",
        taxon_genus="vulpes",
        taxon_species="vulpes",
    )
    db.add(taxonomy)
    db.flush()
    f = make_file(db, deployment_id=deployment.id)
    make_detection(
        db, file_id=f.id, category="animal", confidence=0.9,
        label="fox", label_taxonomy_id=taxonomy.id,
    )
    db.commit()

    resp = _export(client, project.id, "spatial", "geojson")
    assert resp.status_code == 200
    payload = json.loads(resp.content)
    assert payload["type"] == "FeatureCollection"

    # Two genuinely spatial layers only; the per-detection points are gone.
    layers = {feat["properties"]["layer"] for feat in payload["features"]}
    assert layers == {"deployments", "species_summary"}

    summary = next(
        feat for feat in payload["features"]
        if feat["properties"]["layer"] == "species_summary"
    )
    props = summary["properties"]
    assert props["classification_label"] == "fox"
    assert props["scientific_name"] == "Vulpes vulpes"
    assert props["taxon_genus"] == "vulpes"
    assert props["taxon_species"] == "vulpes"
    assert props["total_count"] == 1

    for feat in payload["features"]:
        assert feat["geometry"]["type"] == "Point"
        lon, lat = feat["geometry"]["coordinates"]
        assert lon == site.longitude
        assert lat == site.latitude


def test_export_spatial_shapefile_zip(client, db):
    project, _site, deployment = _build_simple_project(db)
    f = make_file(db, deployment_id=deployment.id)
    make_detection(db, file_id=f.id, category="animal", confidence=0.9, label="fox")
    db.commit()

    resp = _export(client, project.id, "spatial", "shapefile")
    assert resp.status_code == 200

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = set(zf.namelist())
    expected = {
        "deployments.shp", "deployments.shx", "deployments.dbf", "deployments.prj",
        "species_summary.shp", "species_summary.shx", "species_summary.dbf",
        "species_summary.prj",
    }
    assert expected.issubset(names)
    assert not any(n.startswith("observations.") for n in names)


def test_export_spatial_gpkg(client, db):
    project, _site, deployment = _build_simple_project(db)
    taxonomy = LabelTaxonomy(
        id=str(uuid.uuid4()),
        classification_model_id="TEST-MODEL",
        name="fox",
        scientific_name="Vulpes vulpes",
        level="species",
        taxon_genus="vulpes",
        taxon_species="vulpes",
    )
    db.add(taxonomy)
    db.flush()
    f = make_file(db, deployment_id=deployment.id)
    make_detection(
        db, file_id=f.id, category="animal", confidence=0.9,
        label="fox", label_taxonomy_id=taxonomy.id,
    )
    db.commit()

    resp = _export(client, project.id, "spatial", "gpkg")
    assert resp.status_code == 200

    # Round-trip through sqlite3 to confirm the feature tables and that the
    # species_summary attributes are actually populated (not silently blank).
    with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as tmp:
        tmp.write(resp.content)
        tmp_path = tmp.name
    try:
        conn = sqlite3.connect(tmp_path)
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM gpkg_contents ORDER BY table_name"
            )
        }
        row = conn.execute(
            "SELECT classification_label, scientific_name, taxon_species, "
            "total_count FROM species_summary"
        ).fetchone()
        conn.close()
    finally:
        import os

        os.unlink(tmp_path)
    assert tables == {"deployments", "species_summary"}
    assert row == ("fox", "Vulpes vulpes", "vulpes", 1)


# ---------------------------------------------------------------------------
# CamTrap DP
# ---------------------------------------------------------------------------


def test_export_camtrap_dp_happy_path(client, db):
    project, _site, deployment = _build_simple_project(db, timezone="Europe/Amsterdam")
    # Link detection to a taxonomy row for scientificName.
    taxonomy = LabelTaxonomy(
        id=str(uuid.uuid4()),
        classification_model_id="TEST-MODEL",
        name="fox",
        scientific_name="Vulpes vulpes",
        level="species",
    )
    db.add(taxonomy)
    db.flush()

    f = make_file(
        db,
        deployment_id=deployment.id,
        captured_at_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    make_detection(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.9,
        label="fox",
        scientific_name="fox",
        label_confidence=0.88,
        label_taxonomy_id=taxonomy.id,
    )
    db.commit()

    resp = _run_camtrap_dp_export(client, db, project.id)
    assert resp.status_code == 200

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = set(zf.namelist())
        assert names == {
            "datapackage.json",
            "deployments.csv",
            "media.csv",
            "observations.csv",
        }
        dp = json.loads(zf.read("datapackage.json"))
        deps_rows = list(csv.reader(io.StringIO(zf.read("deployments.csv").decode())))
        media_rows = list(csv.reader(io.StringIO(zf.read("media.csv").decode())))
        obs_rows = list(csv.reader(io.StringIO(zf.read("observations.csv").decode())))

    assert dp["title"] == project.name
    assert dp["name"].startswith("addaxai-")
    assert dp["temporal"]["start"] == "2024-06-15"
    assert any(
        entry["scientificName"] == "Vulpes vulpes" for entry in dp["taxonomic"]
    )

    # CSV header sanity.
    assert deps_rows[0][0] == "deploymentID"
    assert media_rows[0] == [
        "mediaID", "deploymentID", "captureMethod", "timestamp",
        "filePath", "filePublic", "fileName", "fileMediatype",
        "exifData", "favorite", "mediaComments",
    ]
    assert obs_rows[0][0] == "observationID"
    # One detection → one animal observation row.
    assert len(obs_rows) == 2
    assert obs_rows[1][7] == "animal"
    assert obs_rows[1][9] == "Vulpes vulpes"


def test_export_camtrap_dp_deployment_end_covers_last_day(client, db):
    project = make_project(db, timezone="Europe/Amsterdam")
    site = make_site(db, project_id=project.id, name="alpha", latitude=52.1, longitude=5.1)
    multi_day = make_deployment(
        db,
        site_id=site.id,
        start_date_local=date(2024, 6, 1),
        end_date_local=date(2024, 6, 10),
    )
    single_day = make_deployment(
        db,
        site_id=site.id,
        start_date_local=date(2024, 6, 15),
        end_date_local=date(2024, 6, 15),
    )
    make_file(
        db,
        deployment_id=multi_day.id,
        captured_at_local=datetime(2024, 6, 1, 8, 0, 0),
    )
    make_file(
        db,
        deployment_id=multi_day.id,
        captured_at_local=datetime(2024, 6, 10, 23, 59, 59),
    )
    make_file(
        db,
        deployment_id=single_day.id,
        captured_at_local=datetime(2024, 6, 15, 12, 30, 0),
    )
    db.commit()

    resp = _run_camtrap_dp_export(client, db, project.id)
    assert resp.status_code == 200

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        dep_rows = list(csv.DictReader(io.StringIO(zf.read("deployments.csv").decode())))
        media_rows = list(csv.DictReader(io.StringIO(zf.read("media.csv").decode())))

    by_id = {row["deploymentID"]: row for row in dep_rows}

    assert by_id[multi_day.id]["deploymentStart"] == "2024-06-01T00:00:00+02:00"
    assert by_id[multi_day.id]["deploymentEnd"] == "2024-06-11T00:00:00+02:00"

    assert by_id[single_day.id]["deploymentStart"] == "2024-06-15T00:00:00+02:00"
    assert by_id[single_day.id]["deploymentEnd"] == "2024-06-16T00:00:00+02:00"
    single_start = datetime.fromisoformat(by_id[single_day.id]["deploymentStart"])
    single_end = datetime.fromisoformat(by_id[single_day.id]["deploymentEnd"])
    assert single_end - single_start == timedelta(hours=24)

    assert len(media_rows) == 3
    for row in media_rows:
        dep = by_id[row["deploymentID"]]
        ts = datetime.fromisoformat(row["timestamp"])
        assert datetime.fromisoformat(dep["deploymentStart"]) <= ts
        assert ts <= datetime.fromisoformat(dep["deploymentEnd"])


def test_export_camtrap_dp_deployment_end_uses_next_day_dst_offset(client, db):
    project = make_project(db, timezone="Europe/Amsterdam")
    site = make_site(db, project_id=project.id, name="alpha", latitude=52.1, longitude=5.1)
    # Clocks in Europe/Amsterdam spring forward from +01:00 to +02:00 on 2024-03-31.
    dst_dep = make_deployment(
        db,
        site_id=site.id,
        start_date_local=date(2024, 3, 30),
        end_date_local=date(2024, 3, 31),
    )
    undated_dep = make_deployment(
        db,
        site_id=site.id,
        start_date_local=date(2024, 6, 1),
        end_date_local=None,
    )
    db.commit()

    resp = _run_camtrap_dp_export(client, db, project.id)
    assert resp.status_code == 200

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        dep_rows = list(csv.DictReader(io.StringIO(zf.read("deployments.csv").decode())))

    by_id = {row["deploymentID"]: row for row in dep_rows}

    assert by_id[dst_dep.id]["deploymentStart"] == "2024-03-30T00:00:00+01:00"
    assert by_id[dst_dep.id]["deploymentEnd"] == "2024-04-01T00:00:00+02:00"
    assert by_id[undated_dep.id]["deploymentEnd"].startswith(
        f"{date.today().isoformat()}T00:00:00"
    )


def test_export_camtrap_dp_422_when_no_deployments(client, db, tmp_path):
    project = make_project(db, timezone="UTC")
    db.commit()
    # 422 fires inside /prepare before the worker is dispatched, so we
    # bypass the helper and inspect the prepare response directly.
    resp = client.post(
        f"/api/projects/{project.id}/export/camtrap-dp/prepare",
        json={"output_dir": str(tmp_path)},
    )
    assert resp.status_code == 422


def test_export_camtrap_dp_blank_row_for_file_without_detections(client, db):
    project, _site, deployment = _build_simple_project(db)
    f = make_file(
        db,
        deployment_id=deployment.id,
        captured_at_local=datetime(2024, 6, 15, 9, 0, 0),
        observation_type="blank",
    )
    db.commit()

    resp = _run_camtrap_dp_export(client, db, project.id)
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        obs_rows = list(csv.reader(io.StringIO(zf.read("observations.csv").decode())))
    assert len(obs_rows) == 2
    assert obs_rows[1][0].startswith("obs-blank-")
    assert obs_rows[1][7] == "blank"
    assert obs_rows[1][2] == f.id


def test_export_camtrap_dp_keeps_boxes_when_the_file_reads_blank(client, db):
    """Camtrap DP writes one observation per track, so it must never
    drop a card it holds. The blank branch used to also fire on the
    stored observation_type, which was near-equivalent while that column
    was derived over every frame. It is not equivalent now: this video's
    stored type is a stale blank, yet it still has a card on frame 50,
    and that card has to reach the archive."""
    project, _site, deployment = _build_simple_project(db)
    f = make_file(
        db,
        deployment_id=deployment.id,
        captured_at_local=datetime(2024, 6, 15, 9, 0, 0),
        file_type="video",
        file_format="mp4",
        best_frame_number=3,
        observation_type="blank",
    )
    make_video_box(
        db,
        file_id=f.id,
        category="animal",
        confidence=0.9,
        frame_number=50,
        label="deer",
    )
    db.commit()

    resp = _run_camtrap_dp_export(client, db, project.id)
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        obs_rows = list(csv.reader(io.StringIO(zf.read("observations.csv").decode())))

    media_rows = [r for r in obs_rows[1:] if r[6] == "media"]
    assert media_rows, "the box was dropped from the archival export"
    assert not any(r[0].startswith("obs-blank-") for r in media_rows)


def test_export_camtrap_dp_leaves_out_files_without_date(client, db):
    """CamtrapDP requires a timestamp on media rows and eventStart/eventEnd
    on observation rows, so a file with no capture date cannot be
    represented: an empty string there fails validation in the camtrapdp
    R package and GBIF ingestion, poisoning the whole package. Such
    files are left out; the export dialog warns about them via the
    /files-without-date count."""
    project, _site, deployment = _build_simple_project(db)
    dated = make_file(
        db,
        deployment_id=deployment.id,
        captured_at_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    # make_file coalesces None to a default date, so null it afterwards.
    dateless = make_file(db, deployment_id=deployment.id)
    dateless.captured_at_local = None
    make_detection(db, file_id=dateless.id, category="animal", confidence=0.9)
    db.commit()

    resp = _run_camtrap_dp_export(client, db, project.id)
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        media_rows = list(csv.reader(io.StringIO(zf.read("media.csv").decode())))
        obs_rows = list(csv.reader(io.StringIO(zf.read("observations.csv").decode())))

    media_ids = {r[0] for r in media_rows[1:]}
    assert dated.id in media_ids
    assert dateless.id not in media_ids
    # No observation row references the dateless file, and every emitted
    # row has non-empty eventStart / eventEnd.
    assert not any(r[2] == dateless.id for r in obs_rows[1:])
    assert all(r[4] and r[5] for r in obs_rows[1:])


def test_files_without_date_count_endpoint(client, db):
    """The CamtrapDP export dialog warns using this count."""
    project, _site, deployment = _build_simple_project(db)
    make_file(
        db,
        deployment_id=deployment.id,
        captured_at_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    dateless = make_file(db, deployment_id=deployment.id)
    dateless.captured_at_local = None
    db.commit()

    resp = client.get(f"/api/projects/{project.id}/files-without-date")
    assert resp.status_code == 200
    assert resp.json() == {"count": 1}


def test_export_camtrap_dp_emits_media_and_sequence_rows(client, db):
    """Camtrap-DP dual model: one media-level row per bounding box, plus
    one event-level row per species carrying the effective (human) count
    with no bbox. Replaces the retired box-less observation flow."""
    from app.api.crud.sequence_observation import (
        calculate_max_n_for_sequence,
        set_human_count,
    )

    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    ev = make_sequence_with_files(
        db,
        deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    det = make_detection(
        db,
        file_id=ev.files[0].id,
        category="animal",
        confidence=0.9,
        label="deer",
        bbox_x=0.1,
        bbox_y=0.1,
        bbox_width=0.2,
        bbox_height=0.2,
    )
    tax = LabelTaxonomy(
        name="deer", level="species", classification_model_id="",
        project_id=project.id, common_name="Deer",
        scientific_name="Cervidae",
    )
    db.add(tax)
    db.flush()
    det.label_taxonomy_id = tax.id
    # The MaxN rebuild groups by label_taxonomy_id in SQL, so the link has
    # to reach the database first (the session runs autoflush=False, like
    # the app's; every production caller has committed by this point).
    db.flush()
    obs = calculate_max_n_for_sequence(db, ev.id, project.counting_threshold)
    db.flush()
    # Human bumps the deer count to 3 (more than any single frame showed).
    set_human_count(db, obs[0].id, 3)
    db.commit()

    resp = _run_camtrap_dp_export(client, db, project.id)
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        headers, *obs_rows = csv.reader(
            io.StringIO(zf.read("observations.csv").decode())
        )

    level_i = headers.index("observationLevel")
    count_i = headers.index("count")
    bx_i = headers.index("bboxX")
    sci_i = headers.index("scientificName")

    media = [r for r in obs_rows if r[level_i] == "media"]
    sequence = [r for r in obs_rows if r[level_i] == "event"]
    # One media-level row per box (the deer detection), bbox set, count 1.
    assert len(media) == 1
    assert media[0][bx_i] != ""
    assert media[0][count_i] == "1"
    # One event-level row per species carrying the effective count (3),
    # no bbox, with the resolved scientific name.
    assert len(sequence) == 1
    assert sequence[0][count_i] == "3"
    assert sequence[0][bx_i] == ""
    assert sequence[0][sci_i] == "Cervidae"


# ---------------------------------------------------------------------------
# Unit tests for the pure serializers
# ---------------------------------------------------------------------------


def test_slugify_edges():
    assert export_formats.slugify("My Project!") == "my-project"
    assert export_formats.slugify("under_score name") == "under-score-name"
    assert export_formats.slugify("   ") == "project"


def test_make_gpkg_point_blob_layout():
    blob = export_formats.make_gpkg_point_blob(5.1, 52.1)
    # Header: 'GP' + version(0) + flags(1) + srid(4326, LE int32) = 8 bytes
    assert blob[:2] == b"GP"
    assert blob[2] == 0
    assert blob[3] == 1
    assert int.from_bytes(blob[4:8], "little", signed=True) == 4326
    # WKB Point: byte-order(1) + type(1) + X + Y = 1+4+8+8 = 21 bytes
    assert len(blob) == 8 + 21
    assert blob[8] == 1
    assert int.from_bytes(blob[9:13], "little") == 1


def test_write_csv_roundtrip(tmp_path):
    """Rows stream from a generator into the file; the count is of data
    rows; line ends stay \\r\\n and there is no BOM, as before."""
    target = tmp_path / "t.csv"
    written = export_formats.write_csv(
        target, ["a", "b"], (r for r in [[1, "x"], [2, "y,z"]]), escape_formulas=True
    )
    raw = target.read_bytes()
    assert written == 2
    assert raw == b'a,b\r\n1,x\r\n2,"y,z"\r\n'


def test_write_csv_writes_tsv(tmp_path):
    target = tmp_path / "t.tsv"
    export_formats.write_csv(
        target, ["a", "b"], [[1, "x y"]], delimiter="\t", escape_formulas=True
    )
    assert target.read_bytes() == b"a\tb\r\n1\tx y\r\n"


_FORMULA_ROW = ["=1+2", "+1", "-1", "@SUM(A1)", "\tx", "\rx", "a=b", "", -1.5, -3, None]


def test_write_csv_escapes_text_a_spreadsheet_would_run(tmp_path):
    """Text starting with = + - @ tab or CR gets a ' in front; text with
    the character further in, numbers (also negative ones) and empty
    cells stay as they are. Same in a TSV."""
    for delimiter, suffix in ((",", "csv"), ("\t", "tsv")):
        target = tmp_path / f"t.{suffix}"
        export_formats.write_csv(
            target, ["h"] * 11, [_FORMULA_ROW], delimiter=delimiter, escape_formulas=True
        )
        with open(target, newline="", encoding="utf-8") as f:
            _header, row = list(csv.reader(f, delimiter=delimiter))
        assert row == [
            "'=1+2", "'+1", "'-1", "'@SUM(A1)", "'\tx", "'\rx", "a=b", "", "-1.5", "-3", "",
        ]


def test_write_csv_without_escaping_writes_values_unchanged(tmp_path):
    """Camtrap DP is read by other programs, not opened as a sheet: no '."""
    target = tmp_path / "t.csv"
    export_formats.write_csv(target, ["h"] * 11, [_FORMULA_ROW], escape_formulas=False)
    with open(target, newline="", encoding="utf-8") as f:
        _header, row = list(csv.reader(f))
    assert row == ["=1+2", "+1", "-1", "@SUM(A1)", "\tx", "\rx", "a=b", "", "-1.5", "-3", ""]


def test_write_csv_makes_the_caller_choose_escaping(tmp_path):
    with pytest.raises(TypeError):
        export_formats.write_csv(tmp_path / "t.csv", ["a"], [["x"]])


def test_write_xlsx_stores_formula_text_as_text(tmp_path):
    """openpyxl turns text starting with = into a formula. It is stored as
    a text cell instead, as typed and with no ' in front; other values
    keep their type."""
    from openpyxl import load_workbook

    target = tmp_path / "out.xlsx"
    export_formats.write_xlsx_multi(
        [("S", ["a", "b", "c", "d"], [["=1+2", "+1", -1.5, "plain"]])], target
    )
    ws = load_workbook(target)["S"]
    cells = list(ws.iter_rows(min_row=2))[0]
    assert [c.value for c in cells] == ["=1+2", "+1", -1.5, "plain"]
    assert [c.data_type for c in cells] == ["s", "s", "n", "s"]


def test_exports_escape_formula_text_except_camtrap_dp(client, db, tmp_path):
    """A site named like a formula: the tables CSV and TSV escape it, the
    workbook holds it as text, Camtrap DP keeps it raw. A negative
    longitude stays a number everywhere."""
    from openpyxl import load_workbook

    project, site, deployment = _build_simple_project(db)
    site.name = "=1+2"
    site.longitude = -5.1
    make_file(db, deployment_id=deployment.id)
    db.commit()

    for fmt, delimiter in (("csv", ","), ("tsv", "\t")):
        written = _export(client, project.id, "deployments", fmt=fmt)
        assert written.status_code == 200
        rows = list(csv.DictReader(io.StringIO(written.content.decode()), delimiter=delimiter))
        assert rows[0]["site_name"] == "'=1+2"
        assert rows[0]["longitude"] == "-5.1"

    workbook = _export(client, project.id, "deployments", fmt="xlsx")
    ws = load_workbook(io.BytesIO(workbook.content))["Deployments"]
    header = [c.value for c in ws[1]]
    cell = ws.cell(row=2, column=header.index("site_name") + 1)
    assert (cell.value, cell.data_type) == ("=1+2", "s")
    assert ws.cell(row=2, column=header.index("longitude") + 1).value == -5.1

    resp = _run_camtrap_dp_export(client, db, project.id)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        deps = list(csv.DictReader(io.StringIO(zf.read("deployments.csv").decode())))
    assert deps[0]["locationName"] == "=1+2"


def test_scoped_rows_defer_exif_blob(db):
    """iter_scoped_files must not pull File.exif_data into the sort, nor
    decode File.frames_processed on every joined row.

    The export never reads the per-file EXIF JSON blob, so it is deferred.
    Loading it dragged ~70k blobs through SQLite's ORDER BY sorter and
    blew up the temp file with SQLITE_FULL on large projects. Asserting
    the column is unloaded pins the fix in place.
    """
    from sqlalchemy import inspect

    from app.api.crud.export import iter_scoped_files

    project = make_project(db)
    site = make_site(db, project_id=project.id)
    deployment = make_deployment(db, project_id=project.id, site_id=site.id)
    file_obj = make_file(
        db,
        deployment_id=deployment.id,
        exif_data={"Make": "RECONYX", "huge": "x" * 5000},
    )
    make_detection(db, file_id=file_obj.id, category="animal", confidence=0.9)

    # Expire so the query reloads from the DB; otherwise the freshly built
    # instance sits in the identity map with exif_data already populated and
    # defer() has nothing to unload.
    db.expire_all()

    files = list(iter_scoped_files(db, project))

    assert files, "expected at least one scoped file"
    returned_file = files[0].file
    # Deferred: exif_data is not loaded until explicitly touched.
    assert "exif_data" in inspect(returned_file).unloaded
    assert "frames_processed" in inspect(returned_file).unloaded
    # But it is still reachable when something does ask for it.
    assert returned_file.exif_data["Make"] == "RECONYX"


def test_write_xlsx_multi_roundtrip(tmp_path):
    """write_only mode still produces a readable multi-sheet workbook.

    Pins the memory-bounded writer every XLSX export uses: rows stream
    into the sheet rather than building an in-memory cell graph, but the
    file must load back with the same sheet names and cell values.
    """
    from openpyxl import load_workbook

    sheets = [
        ("Alpha", ["a", "b"], [[1, "x"], [2, "y"]]),
        ("Beta", ["c"], [["only"]]),
    ]
    target = tmp_path / "out.xlsx"
    export_formats.write_xlsx_multi(sheets, target)

    wb = load_workbook(target)
    assert wb.sheetnames == ["Alpha", "Beta"]
    assert list(wb["Alpha"].iter_rows(values_only=True)) == [
        ("a", "b"),
        (1, "x"),
        (2, "y"),
    ]
    assert list(wb["Beta"].iter_rows(values_only=True)) == [("c",), ("only",)]


def test_sequences_by_file_survives_bound_parameter_limit(db):
    """Regression: large folder runs crashed the save step with
    "too many SQL variables" because `_sequences_by_file` built one
    `IN (?, ?, ...)` over every scoped file id (Simon's 45k-file run).

    Reproduced at small scale by lowering SQLite's bound-parameter limit
    on the shared test connection to the old-build value (999). With more
    than 999 files in one sequence scope, the un-chunked query raises; the
    chunked helper (900 per batch) must return the full mapping instead.
    """
    import sqlite3

    from app.api.crud.export import _sequences_by_file
    from app.db.sql_params import SQL_VAR_CHUNK

    project = make_project(db)
    site = make_site(db, project_id=project.id)
    deployment = make_deployment(db, site_id=site.id, project_id=project.id)

    # One sequence holding more files than the (lowered) parameter limit, so the
    # id list spans more than one chunk.
    n_files = SQL_VAR_CHUNK + 200
    sequence = make_sequence_with_files(
        db,
        deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 1, 1, 12, 0, 0),
        files_verified=[False] * n_files,
    )
    file_ids = [
        fid
        for (fid,) in db.query(File.id)
        .filter(File.deployment_id == deployment.id)
        .all()
    ]
    assert len(file_ids) == n_files

    raw = db.connection().connection
    raw = getattr(raw, "dbapi_connection", raw)
    previous = raw.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
    try:
        result = _sequences_by_file(db, file_ids)
    finally:
        raw.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, previous)

    assert len(result) == n_files
    assert all(ev.id == sequence.id for ev in result.values())


# ---------------------------------------------------------------------------
# Camtrap DP is an external standard: observationType has a fixed vocabulary
# ---------------------------------------------------------------------------


def test_camtrap_observation_type_translates_raw_categories():
    """`observation_type` and `Detection.category` carry the detector's own
    words everywhere in the app, so a marine model's `shark` reaches the
    folder tree and the generic CSV intact. Camtrap DP cannot take it: the
    standard has no marine categories and expects all wildlife under
    `animal` with the species in `scientificName`. This function is the
    only place that translation happens."""
    from app.api.crud.export import (
        CAMTRAP_OBSERVATION_TYPES,
        _obs_type_from_category,
    )

    # MegaDetector's three, including the one that is renamed.
    assert _obs_type_from_category("animal") == "animal"
    assert _obs_type_from_category("person") == "human"
    assert _obs_type_from_category("vehicle") == "vehicle"
    assert _obs_type_from_category("blank") == "blank"

    # Anything else is wildlife. No list of marine categories to keep in
    # step with the detectors.
    for category in ("shark", "fish", "turtle", "something_new"):
        assert _obs_type_from_category(category) == "animal"

    # Whatever comes in, what comes out is always in the standard's
    # vocabulary. This is the assertion that protects the export.
    for category in (
        "animal", "person", "vehicle", "blank", "shark", "fish", "",
    ):
        assert _obs_type_from_category(category) in CAMTRAP_OBSERVATION_TYPES


def test_spatial_detection_count_counts_one_card_per_track(client, db):
    """A map bubble must count what the Labels grid holds. A tracked
    animal has a box on every sampled frame but one card, on its
    representative frame; counting every box made the deployments layer
    report 220 where detections.csv listed 32."""
    project, _site, deployment = _build_simple_project(db)
    video = make_file(
        db,
        deployment_id=deployment.id,
        file_type="video",
        file_format="mp4",
        best_frame_number=3,
    )
    track = make_track(
        db, file_id=video.id, start_frame=3, end_frame=11,
        representative_frame_number=3,
    )
    for frame in (3, 7, 11):
        make_detection(
            db, file_id=video.id, category="animal", confidence=0.9,
            label="fox", frame_number=frame, track_id=track.id,
        )
    db.commit()

    resp = _export(client, project.id, "spatial", "geojson")
    assert resp.status_code == 200
    payload = json.loads(resp.content)
    dep_feature = next(
        feat for feat in payload["features"]
        if feat["properties"]["layer"] == "deployments"
    )
    assert dep_feature["properties"]["detection_count"] == 1


def test_export_camtrap_dp_variant_rows(client, db):
    """A variant class exports the plain binomial as scientificName, written
    in full (the standard and GBIF match on "Vulpes vulpes", never on the
    "V. vulpes" the app shows); the variant itself fills lifeStage or sex
    when it fits the standard's vocabulary and rides in observationComments
    otherwise. The taxonomic scope deduplicates variants into one species
    entry."""
    project, _site, deployment = _build_simple_project(
        db, timezone="Europe/Amsterdam"
    )

    def _variant_row(variant: str) -> LabelTaxonomy:
        row = LabelTaxonomy(
            id=str(uuid.uuid4()),
            classification_model_id="TEST-MODEL",
            name=f"red fox {variant}",
            level="variant",
            taxon_class="mammalia",
            taxon_order="carnivora",
            taxon_family="canidae",
            taxon_genus="vulpes",
            taxon_species="vulpes",
            taxon_variant=variant,
            common_name=f"Red fox {variant}",
            scientific_name=f"V. vulpes ({variant})",
        )
        db.add(row)
        db.flush()
        return row

    for variant in ("adult", "male", "melanistic"):
        taxonomy = _variant_row(variant)
        f = make_file(
            db,
            deployment_id=deployment.id,
            captured_at_local=datetime(2024, 6, 15, 9, 0, 0),
        )
        make_detection(
            db,
            file_id=f.id,
            category="animal",
            confidence=0.9,
            label=taxonomy.name,
            scientific_name=taxonomy.scientific_name,
            label_confidence=0.88,
            label_taxonomy_id=taxonomy.id,
        )
    db.commit()

    resp = _run_camtrap_dp_export(client, db, project.id)
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        dp = json.loads(zf.read("datapackage.json"))
        obs_rows = list(
            csv.reader(io.StringIO(zf.read("observations.csv").decode()))
        )

    header = obs_rows[0]
    i_sci = header.index("scientificName")
    i_life = header.index("lifeStage")
    i_sex = header.index("sex")
    i_comments = header.index("observationComments")

    data = obs_rows[1:]
    assert len(data) == 3
    # Every row carries the real binomial, never the qualified leaf name.
    assert {r[i_sci] for r in data} == {"Vulpes vulpes"}

    by_life = {r[i_life] for r in data}
    by_sex = {r[i_sex] for r in data}
    assert "adult" in by_life
    assert "male" in by_sex
    # The non-enum variant survives in the comments instead.
    assert any("variant: melanistic" in r[i_comments] for r in data)
    # An enum-mapped variant does not leak into the comments.
    assert not any("variant: adult" in r[i_comments] for r in data)

    # One species entry in the taxonomic scope, at species rank.
    fox_entries = [
        e for e in dp["taxonomic"] if e["scientificName"] == "Vulpes vulpes"
    ]
    assert len(fox_entries) == 1
    assert fox_entries[0]["taxonRank"] == "species"


# ---------------------------------------------------------------------------
# Paired cameras in the deployment exports
# ---------------------------------------------------------------------------


def test_export_deployments_rows_carry_paired_cameras(db):
    from app.api.crud.export import build_deployments_rows

    project, _site, deployment = _build_simple_project(db)
    deployment.paired_cameras = True
    db.commit()

    headers, rows = build_deployments_rows(db, project)
    assert "paired_cameras" in headers
    assert rows[0][headers.index("paired_cameras")] == "true"


def test_export_camtrap_dp_tags_paired_cameras(client, db):
    """Camtrap DP defines a deployment as one camera, so a paired
    deployment says so in deploymentTags, next to the user's own tags."""
    project, _site, deployment = _build_simple_project(db, timezone="Europe/Amsterdam")
    deployment.paired_cameras = True
    deployment.tags = {"season": "wet"}
    make_file(db, deployment_id=deployment.id, captured_at_local=datetime(2024, 6, 15, 9, 0, 0))
    db.commit()

    resp = _run_camtrap_dp_export(client, db, project.id)
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        deps_rows = list(csv.reader(io.StringIO(zf.read("deployments.csv").decode())))
    tags_col = deps_rows[0].index("deploymentTags")
    assert deps_rows[1][tags_col] == "season:wet | paired_cameras:true"


# ---------------------------------------------------------------------------
# Cohorts (sex, life stage, behaviour), sequence notes and the file marks
# ---------------------------------------------------------------------------


def _deer_sequence_with_cohorts(db):
    """A deer sequence with a note: the AI row set to male, plus a split-off
    juvenile female. Returns (project, sequence)."""
    from app.api.crud.sequence_observation import (
        calculate_max_n_for_sequence,
        set_observation_attributes,
        set_sequence_notes,
        split_observation,
    )

    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    ev = make_sequence_with_files(
        db, deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    for _ in range(3):
        make_detection(
            db, file_id=ev.files[0].id, category="animal", confidence=0.9,
            label="deer", bbox_x=0.1, bbox_y=0.1, bbox_width=0.2, bbox_height=0.2,
        )
    (deer,) = calculate_max_n_for_sequence(db, ev.id, project.counting_threshold)
    db.flush()
    set_observation_attributes(db, deer.id, sex="male")
    cohort = split_observation(db, deer.id)
    set_observation_attributes(db, cohort.id, sex="female", life_stage="juvenile")
    set_sequence_notes(db, ev.id, "with mother")
    db.commit()
    return project, ev


def test_export_observations_one_row_per_cohort(client, db):
    project, _ev = _deer_sequence_with_cohorts(db)
    resp = _export(client, project.id, "observations", "csv")
    headers, *rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    cols = [
        headers.index(c)
        for c in ("count", "sex", "life_stage", "behavior", "sequence_notes")
    ]
    # The sequence's note repeats on each of its rows.
    assert [[r[i] for i in cols] for r in rows] == [
        ["2", "male", "", "", "with mother"],
        ["1", "female", "juvenile", "", "with mother"],
    ]


def test_export_camtrap_dp_sequence_rows_carry_the_cohort_fields(client, db):
    """One event-level row per cohort. Unknown is blank, never "unknown":
    Camtrap DP's sex / lifeStage enums have no such value. The sequence's note
    goes to observationComments of each of its rows."""
    project, _ev = _deer_sequence_with_cohorts(db)
    resp = _run_camtrap_dp_export(client, db, project.id)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        headers, *obs_rows = csv.reader(
            io.StringIO(zf.read("observations.csv").decode())
        )
    level_i = headers.index("observationLevel")
    cols = [
        headers.index(c)
        for c in ("count", "sex", "lifeStage", "behavior", "observationComments")
    ]
    sequence = [r for r in obs_rows if r[level_i] == "event"]
    assert [[r[i] for i in cols] for r in sequence] == [
        ["2", "male", "", "", "with mother"],
        ["1", "female", "juvenile", "", "with mother"],
    ]


def test_export_camtrap_dp_variant_wins_over_the_row_and_comments_join(client, db):
    from app.api.crud.sequence_observation import (
        calculate_max_n_for_sequence,
        set_observation_attributes,
        set_sequence_notes,
    )

    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    ev = make_sequence_with_files(
        db, deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    det = make_detection(
        db, file_id=ev.files[0].id, category="animal", confidence=0.9,
        label="fox pup",
    )
    tax = LabelTaxonomy(
        name="fox pup", level="variant", classification_model_id="",
        project_id=project.id, taxon_genus="vulpes", taxon_species="vulpes",
        taxon_variant="pup", scientific_name="V. vulpes (pup)",
    )
    db.add(tax)
    db.flush()
    det.label_taxonomy_id = tax.id
    db.flush()
    (obs,) = calculate_max_n_for_sequence(db, ev.id, project.counting_threshold)
    db.flush()
    set_observation_attributes(db, obs.id, life_stage="adult")
    set_sequence_notes(db, ev.id, "odd one")
    db.commit()

    resp = _run_camtrap_dp_export(client, db, project.id)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        headers, *obs_rows = csv.reader(
            io.StringIO(zf.read("observations.csv").decode())
        )
    level_i = headers.index("observationLevel")
    (sequence,) = [r for r in obs_rows if r[level_i] == "event"]
    # "pup" is not in the enum, so it rides in the comment, before the note.
    assert sequence[headers.index("lifeStage")] == "adult"
    assert sequence[headers.index("observationComments")] == "variant: pup; odd one"


def test_files_export_carries_the_favourite_and_flag_marks(client, db):
    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    marked = make_file(
        db, deployment_id=deployment.id,
        captured_at_local=datetime(2024, 6, 15, 9, 0, 0),
        favorited=True, flagged=True,
    )
    plain = make_file(
        db, deployment_id=deployment.id,
        captured_at_local=datetime(2024, 6, 15, 10, 0, 0),
    )
    db.commit()

    resp = _export(client, project.id, "files", "csv")
    headers, *rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    by_id = {r[headers.index("file_id")]: r for r in rows}
    fav_i, flag_i = headers.index("is_favorited"), headers.index("is_flagged")
    assert (by_id[marked.id][fav_i], by_id[marked.id][flag_i]) == ("TRUE", "TRUE")
    assert (by_id[plain.id][fav_i], by_id[plain.id][flag_i]) == ("FALSE", "FALSE")

    resp = _run_camtrap_dp_export(client, db, project.id)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        headers, *media = csv.reader(io.StringIO(zf.read("media.csv").decode()))
    by_id = {r[headers.index("mediaID")]: r for r in media}
    assert by_id[marked.id][headers.index("favorite")] == "true"
    assert by_id[plain.id][headers.index("favorite")] == ""


def test_export_camtrap_dp_drops_rejected_boxes(client, db):
    """A rejected box (X, or a relabel to a model's non-label class such as
    "non-animal") sits above the threshold and is verified, so it is in
    scope. Camtrap DP has no place for it: it used to become a media-level
    row with observationType "animal" and scientificName "Non-animal". The
    file whose only box was rejected takes the blank row instead, and a
    file with a real box beside the rejected one keeps just the real one."""
    project, _site, deployment = _build_simple_project(db)
    only_rejected = make_file(
        db,
        deployment_id=deployment.id,
        captured_at_local=datetime(2024, 6, 15, 9, 0, 0),
        observation_type="blank",
    )
    make_detection(
        db,
        file_id=only_rejected.id,
        category="animal",
        confidence=0.9,
        label="non-animal",
        verified=True,
        classification_method="human",
    )
    mixed = make_file(
        db,
        deployment_id=deployment.id,
        captured_at_local=datetime(2024, 6, 15, 10, 0, 0),
    )
    make_detection(
        db,
        file_id=mixed.id,
        category="animal",
        confidence=0.9,
        label="false detection",
        verified=True,
        classification_method="human",
    )
    make_detection(
        db, file_id=mixed.id, category="animal", confidence=0.9, label="deer"
    )
    db.commit()

    resp = _run_camtrap_dp_export(client, db, project.id)
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        rows = list(csv.reader(io.StringIO(zf.read("observations.csv").decode())))
    header, body = rows[0], rows[1:]
    media_id, level, obs_type, sci = (
        header.index("mediaID"),
        header.index("observationLevel"),
        header.index("observationType"),
        header.index("scientificName"),
    )
    names = {r[sci].lower() for r in body}
    assert "non-animal" not in names and "false detection" not in names

    for_only = [r for r in body if r[media_id] == only_rejected.id]
    assert [r[obs_type] for r in for_only] == ["blank"]

    for_mixed = [r for r in body if r[media_id] == mixed.id and r[level] == "media"]
    assert len(for_mixed) == 1 and for_mixed[0][obs_type] == "animal"


def _burst_with_an_undated_photo(db, folder: str):
    """Three photos in one second, inserted out of shooting order, with
    ids whose order is the reverse of the file names, plus one photo
    without a capture time. Only a file-name tie-break reads 0001-0003."""
    project = make_project(db)
    dep = make_deployment(db, project_id=project.id, folder_path=folder)
    second = datetime(2024, 11, 22, 16, 51, 18)
    for name, fid in [("RCNX0003", "a"), ("RCNX0001", "c"), ("RCNX0002", "b")]:
        make_file(
            db,
            id=fid * 32,
            deployment_id=dep.id,
            file_path=f"{folder}/{name}.JPG",
            captured_at_local=second,
        )
    undated = make_file(
        db, id="0" * 32, deployment_id=dep.id, file_path=f"{folder}/RCNX0000.JPG"
    )
    undated.captured_at_local = None
    db.commit()
    return project


def test_same_second_files_export_in_file_name_order_and_undated_last(client, db):
    project = _burst_with_an_undated_photo(db, "/cam")

    _, rows = _csv_table(client, project.id, "files")

    assert [r["relative_path"] for r in rows] == [
        "RCNX0001.JPG", "RCNX0002.JPG", "RCNX0003.JPG", "RCNX0000.JPG",
    ]


def test_boxes_on_one_photo_export_strongest_first(client, db):
    project = make_project(db)
    dep = make_deployment(db, project_id=project.id, folder_path="/cam")
    f = make_file(db, deployment_id=dep.id, file_path="/cam/RCNX0001.JPG")
    # Both over the default counting threshold (0.5), so both are rows.
    weak = make_detection(db, id="a" * 32, file_id=f.id, confidence=0.6)
    strong = make_detection(db, id="b" * 32, file_id=f.id, confidence=0.9)
    db.commit()

    _, rows = _csv_table(client, project.id, "detections")

    assert [r["detection_id"] for r in rows] == [strong.id, weak.id]


def _run_recognition_json_export(client, db, project_id: str, query: str = ""):
    """Prepare, then drive the worker directly, the way
    `_run_camtrap_dp_export` does: no WebSocket in tests, and the worker
    gets its own session on the shared engine so its close() cannot
    detach the fixture's."""
    prepare = client.post(
        f"/api/projects/{project_id}/export/recognition-json/prepare{query}"
    )
    assert prepare.status_code == 202, prepare.text
    job_id = prepare.json()["job_id"]

    from sqlalchemy.orm import sessionmaker

    from app.api.crud import job as job_crud
    from app.workers import recognition_json_export_worker
    from tests.conftest import _engine  # noqa: PLC2701 — shared in-memory engine

    worker_session_factory = sessionmaker(bind=_engine)

    def _fake_get_db():
        s = worker_session_factory()
        try:
            yield s
        finally:
            s.close()

    db.commit()
    with patch.object(recognition_json_export_worker, "get_db", _fake_get_db):
        asyncio.run(
            recognition_json_export_worker.process_recognition_json_export_job(job_id)
        )
    job = job_crud.get_job(db, job_id)
    assert job is not None and job.status == "completed", job.status
    return job.payload["result"]


def test_recognition_json_is_written_into_each_deployment_folder(
    client, db, tmp_path
):
    """One recognition file per deployment, in that deployment's folder,
    each naming only its own files relative to that folder. A deployment
    whose folder is gone (an unplugged drive) is reported and the others
    are still written."""
    project = make_project(db)
    here = make_deployment(db, project_id=project.id, folder_path=str(tmp_path / "a"))
    gone = make_deployment(db, project_id=project.id, folder_path=str(tmp_path / "gone"))
    (tmp_path / "a").mkdir()
    for dep, name in ((here, "a"), (gone, "gone")):
        make_file(
            db,
            deployment_id=dep.id,
            file_path=str(tmp_path / name / f"{name}.jpg"),
        )

    result = _run_recognition_json_export(client, db, project.id)

    assert [w["deployment_id"] for w in result["written"]] == [here.id]
    assert [(s["deployment_id"], s["reason"]) for s in result["skipped"]] == [
        (gone.id, "Folder not found")
    ]
    with open(tmp_path / "a" / "addaxai-recognitions.json") as f:
        payload = json.load(f)
    assert [i["file"] for i in payload["images"]] == ["a.jpg"]
    assert payload["info"]["addaxai"]["export_source"] == "project"


def test_recognition_json_export_honours_the_scope(client, db, tmp_path):
    project = make_project(db)
    deps = []
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        deps.append(
            make_deployment(db, project_id=project.id, folder_path=str(tmp_path / name))
        )

    result = _run_recognition_json_export(
        client, db, project.id, f"?deployment_ids={deps[1].id}"
    )

    assert [w["deployment_id"] for w in result["written"]] == [deps[1].id]
    assert not (tmp_path / "a" / "addaxai-recognitions.json").exists()
    assert (tmp_path / "b" / "addaxai-recognitions.json").is_file()


def test_recognition_json_progress_counts_folders_done(client, db, tmp_path, monkeypatch):
    """The bar and its label read the same thing: folders written so far.
    Reporting the folder in hand read "1 of 4" at 25% before anything
    was written."""
    from app.core.websocket_manager import ws_manager

    project = make_project(db)
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        make_deployment(db, project_id=project.id, folder_path=str(tmp_path / name))
    seen: list[tuple[int, float]] = []

    async def _record(job_id, message, progress, **kw):
        seen.append((kw["data"]["metrics"]["current"], progress))

    monkeypatch.setattr(ws_manager, "send_progress", _record)

    _run_recognition_json_export(client, db, project.id)

    assert seen == [(0, 0.0), (1, 0.5), (2, 1.0)]


# ---------------------------------------------------------------------------
# Image copies (media export)
# ---------------------------------------------------------------------------


def _two_camera_project(db, tmp_path):
    """Two deployments with one dog photo each; cam01's is liked."""
    project = make_project(db, name="media", counting_threshold=0.5)
    deps = {}
    for name, liked in (("cam01", True), ("cam02", False)):
        folder = tmp_path / "drive" / name
        folder.mkdir(parents=True)
        dep = make_deployment(db, project_id=project.id, folder_path=str(folder))
        src = folder / "IMG_1.jpg"
        src.write_bytes(b"x")
        f = make_file(
            db,
            deployment_id=dep.id,
            file_path=str(src),
            observation_type="animal",
            favorited=liked,
        )
        make_detection(db, file_id=f.id, confidence=0.9, label="dog")
        deps[name] = dep
    db.commit()
    return project, deps


def _run_media_export(client, db, project_id: str, body: dict) -> dict:
    """Prepare, then drive the save-outputs worker directly, as the other
    job exports do: no WebSocket in tests."""
    # Every export writes into a folder that exists; the picker only ever
    # returns one.
    Path(body["output_dir"]).mkdir(parents=True, exist_ok=True)
    prepare = client.post(f"/api/projects/{project_id}/export/media/prepare", json=body)
    assert prepare.status_code == 202, prepare.text
    job_id = prepare.json()["job_id"]

    from sqlalchemy.orm import sessionmaker

    from app.api.crud import job as job_crud
    from app.workers import folder_run_save_outputs_worker as worker
    from tests.conftest import _engine  # noqa: PLC2701 — shared in-memory engine

    worker_session_factory = sessionmaker(bind=_engine)

    def _fake_get_db():
        s = worker_session_factory()
        try:
            yield s
        finally:
            s.close()

    db.commit()
    with patch.object(worker, "get_db", _fake_get_db):
        asyncio.run(worker.process_save_outputs_job(job_id))
    job = job_crud.get_job(db, job_id)
    assert job is not None and job.status == "completed", job.error
    return job


def test_media_preview_counts_the_scope_with_the_deployment_folder_in_the_tree(
    client, db, tmp_path
):
    project, deps = _two_camera_project(db, tmp_path)

    whole = client.post(
        f"/api/projects/{project.id}/export/media/preview", json={"media_threshold": 0.5}
    )
    assert whole.status_code == 200, whole.text
    assert whole.json()["in_scope_files"] == 2
    assert whole.json()["by_media_tree"] == {"dog/cam01": 1, "dog/cam02": 1}

    liked = client.post(
        f"/api/projects/{project.id}/export/media/preview",
        json={
            "media_threshold": 0.5,
            "deployment_ids": [deps["cam01"].id, deps["cam02"].id],
            "favorited_only": True,
        },
    )
    assert liked.json()["in_scope_files"] == 1
    assert liked.json()["by_media_tree"] == {"dog/cam01": 1}


def test_media_prepare_refuses_an_empty_deployment_list(client, db, tmp_path):
    """An empty list would resolve to the whole project and still wipe a
    previous export's folder, so the server refuses it itself."""
    project, _ = _two_camera_project(db, tmp_path)
    resp = client.post(
        f"/api/projects/{project.id}/export/media/prepare",
        json={"media_threshold": 0.5, "output_dir": str(tmp_path / "out"), "deployment_ids": []},
    )
    assert resp.status_code == 422
    assert "No deployments" in resp.json()["detail"]

    assert (
        client.post(
            "/api/projects/nope/export/media/prepare",
            json={"media_threshold": 0.5, "output_dir": str(tmp_path / "out")},
        ).status_code
        == 404
    )


def test_media_prepare_queues_the_save_job_and_the_worker_writes_the_scope(
    client, db, tmp_path
):
    project, deps = _two_camera_project(db, tmp_path)
    out = tmp_path / "out"

    job = _run_media_export(
        client,
        db,
        project.id,
        {
            "output_dir": str(out),
            "deployment_ids": [deps["cam01"].id, "not-mine"],
            "media_threshold": 0.5,
            "separate_group_by": "flat",
        },
    )

    assert job.type == "media_export"
    payload = job.payload
    assert payload["project_id"] == project.id
    assert payload["deployment_ids"] == [deps["cam01"].id]
    assert payload["separate_folders"] is True
    assert payload["run_readme"] is False
    assert payload["output_dir"] == str(out)
    assert "csv" not in payload

    media = out / "addaxai-media"
    assert sorted(p.relative_to(media).as_posix() for p in media.rglob("*.jpg")) == [
        "dog/cam01/IMG_1.jpg"
    ]
    assert [p.name for p in out.iterdir()] == ["addaxai-media"]

# ---------------------------------------------------------------------------
# Media preview for a folder run: the one preview endpoint serves both
# surfaces. Moved here from test_folder_runs.py when the folder-run
# endpoint was removed.
# ---------------------------------------------------------------------------


def test_output_preview_endpoint_returns_counts(client, db):
    """A folder run previews through the shared project endpoint. The
    response shape matches the schema, and the tree keeps the folder-run
    layout: no deployment folder segment, because the endpoint reads the
    layout rule off the project mode, as the worker does."""
    from tests.conftest import (
        make_deployment,
        make_detection,
        make_file,
        make_project,
    )

    project = make_project(
        db, name="preview-endpoint", mode="folder_run"
    )
    dep = make_deployment(db, project_id=project.id)
    f = make_file(
        db,
        deployment_id=dep.id,
        observation_type="animal",
        size_bytes=1234,
    )
    make_detection(db, file_id=f.id, confidence=0.95, label="dog")

    resp = client.post(
        f"/api/projects/{project.id}/export/media/preview",
        json={"media_threshold": 0.5, "separate_group_by": "taxonomic"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_files"] == 1
    assert data["image_count"] == 1
    assert data["video_count"] == 0
    assert data["total_bytes"] == 1234
    assert data["files_with_known_size"] == 1
    assert data["dropped_by_filter"] == 0
    assert data["in_scope_files"] == 1
    # Unmapped label under taxonomic grouping → other/<label> (slugged),
    # no source subfolder so no extra path segment.
    assert data["by_media_tree"] == {"other/dog": 1}


def test_output_preview_honours_excluded_label_ids(client, db):
    """Excluding the only species drops the file from in-scope."""
    from tests.conftest import (
        make_deployment,
        make_detection,
        make_file,
        make_project,
    )

    project = make_project(
        db, name="preview-filter", mode="folder_run"
    )
    dep = make_deployment(db, project_id=project.id)
    f = make_file(
        db,
        deployment_id=dep.id,
        observation_type="animal",
        size_bytes=1234,
    )
    make_detection(db, file_id=f.id, confidence=0.95, label="dog")

    resp = client.post(
        f"/api/projects/{project.id}/export/media/preview",
        json={"media_threshold": 0.5, "excluded_label_ids": ["dog"]},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["dropped_by_filter"] == 1
    assert data["in_scope_files"] == 0
    assert data["by_media_tree"] == {}


def test_output_preview_anonymise_reaches_the_estimate(client, db, tmp_path):
    """``anonymise`` must be declared on the request schema. Pydantic drops
    a field it does not know without a word (the `run_readme` story), and
    the footer would then quote the container size for a save that writes
    blurred stills."""
    from tests.conftest import make_deployment, make_file, make_project

    project = make_project(db, name="preview-blur", mode="folder_run")
    dep = make_deployment(db, project_id=project.id)
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"x" * 100)
    make_file(
        db,
        deployment_id=dep.id,
        file_path="/cam/clip.mp4",
        file_type="video",
        file_format="mp4",
        observation_type="blank",
        size_bytes=5000,
        best_frame_number=0,
        best_frame_path=str(frame),
    )
    url = f"/api/projects/{project.id}/export/media/preview"

    whole = client.post(url, json={"media_threshold": 0.5, "include_empty": True})
    assert whole.status_code == 200
    assert whole.json()["in_scope_bytes"] == 5000

    blurred = client.post(
        url, json={"media_threshold": 0.5, "include_empty": True, "anonymise": True}
    )
    assert blurred.status_code == 200
    assert blurred.json()["in_scope_bytes"] == 100


# ---------------------------------------------------------------------------
# Every export writes into a picked folder
# ---------------------------------------------------------------------------


def _two_sited_deployments(db):
    project = make_project(db, timezone="UTC")
    deployments = []
    for i, name in enumerate(("alpha", "beta")):
        site = make_site(db, project_id=project.id, name=name, latitude=52 + i, longitude=5)
        dep = make_deployment(db, site_id=site.id, start_date_local=date(2024, 6, 1))
        f = make_file(db, deployment_id=dep.id, captured_at_local=datetime(2024, 6, 2, 9))
        make_detection(db, file_id=f.id, category="animal", confidence=0.9, label="deer")
        deployments.append(dep)
    db.commit()
    return project, deployments


def test_csv_writes_five_files_and_a_second_export_never_overwrites(client, db, tmp_path):
    project, _site, deployment = _build_simple_project(db)
    project.name = "Kenya 2024"
    make_file(db, deployment_id=deployment.id)
    db.commit()
    url = f"/api/projects/{project.id}/export/tables"
    today = date.today().isoformat()

    csv_body = {"output_dir": str(tmp_path), "format": "csv", "include_frames": False}
    first = client.post(url, json=csv_body)
    assert first.status_code == 200, first.text
    assert first.json() == {
        "output_dir": str(tmp_path),
        "files": [
            f"{kind}-kenya-2024-{today}.csv"
            for kind in ("summary", "counts", "detections", "files", "deployments")
        ],
    }
    files_csv = tmp_path / f"files-kenya-2024-{today}.csv"
    files_csv.write_text("the user's own edits")

    second = client.post(url, json=csv_body)
    assert second.json()["files"][3] == f"files-kenya-2024-{today}_2.csv"
    assert files_csv.read_text() == "the user's own edits"

    xlsx = client.post(url, json={"output_dir": str(tmp_path), "include_frames": False})
    assert xlsx.json()["files"] == [f"spreadsheet-kenya-2024-{today}.xlsx"]


def test_every_export_refuses_a_missing_folder_and_an_empty_selection(client, db, tmp_path):
    project, _deps = _two_sited_deployments(db)
    for endpoint in ("tables", "spatial", "camtrap-dp/prepare"):
        url = f"/api/projects/{project.id}/export/{endpoint}"
        # `include_frames` is the tables export's own choice; the others
        # ignore it.
        missing = client.post(
            url, json={"output_dir": str(tmp_path / "nope"), "include_frames": False}
        )
        assert missing.status_code == 400, endpoint
        assert "Choose a folder" in missing.json()["detail"]
        empty = client.post(
            url,
            json={"output_dir": str(tmp_path), "deployment_ids": [], "include_frames": False},
        )
        assert empty.status_code == 422, endpoint
    assert list(tmp_path.iterdir()) == []


def test_spatial_covers_only_the_selected_deployments(client, db, tmp_path):
    project, (alpha, beta) = _two_sited_deployments(db)

    resp = _export(client, project.id, "spatial", "geojson", deployment_ids=[alpha.id])

    features = json.loads(resp.content)["features"]
    deployment_ids = {
        f["properties"]["deployment_id"]
        for f in features
        if f["properties"]["layer"] == "deployments"
    }
    assert deployment_ids == {alpha.id}


def test_camtrap_dp_covers_only_the_selected_deployments(client, db):
    project, (alpha, beta) = _two_sited_deployments(db)

    resp = _run_camtrap_dp_export(client, db, project.id, deployment_ids=[beta.id])

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        deployments = list(csv.DictReader(io.StringIO(zf.read("deployments.csv").decode())))
        media = list(csv.DictReader(io.StringIO(zf.read("media.csv").decode())))
    assert [d["deploymentID"] for d in deployments] == [beta.id]
    assert {m["deploymentID"] for m in media} == {beta.id}


def test_location_exports_refuse_a_selection_without_any_site(client, db, tmp_path):
    """Spatial and Camtrap DP leave deployments without coordinates out, so
    a selection of only those would be an empty file: refused instead."""
    project, (alpha, _beta) = _two_sited_deployments(db)
    no_site = make_deployment(db, project_id=project.id, site_id=None)
    db.commit()

    for endpoint, ok_status in (("spatial", 200), ("camtrap-dp/prepare", 202)):
        url = f"/api/projects/{project.id}/export/{endpoint}"
        resp = client.post(url, json={"output_dir": str(tmp_path), "deployment_ids": [no_site.id]})
        assert resp.status_code == 422, endpoint
        assert "needs at least one deployment with a camera site" in resp.json()["detail"]
        ok = client.post(
            url, json={"output_dir": str(tmp_path), "deployment_ids": [no_site.id, alpha.id]}
        )
        assert ok.status_code == ok_status, endpoint


def test_a_long_project_name_is_shortened_in_file_names(client, db, tmp_path):
    """A project name may be 255 characters, a file name 255 bytes: the
    name part is capped so kind, date and extension still fit."""
    project, _site, _deployment = _build_simple_project(db)
    project.name = "Wolves " * 36  # 252 characters
    db.commit()

    resp = client.post(
        f"/api/projects/{project.id}/export/tables",
        json={"output_dir": str(tmp_path), "format": "xlsx", "include_frames": False},
    )

    assert resp.status_code == 200, resp.text
    slug = ("wolves-" * 9)[: export_formats.EXPORT_NAME_MAX_CHARS]
    assert resp.json()["files"] == [f"spreadsheet-{slug}-{date.today().isoformat()}.xlsx"]


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions, not root"
)
def test_a_folder_without_write_access_is_a_readable_error(client, db, tmp_path):
    project, _site, _deployment = _build_simple_project(db)
    db.commit()
    tmp_path.chmod(0o555)
    try:
        for endpoint in ("tables", "spatial"):
            resp = client.post(
                f"/api/projects/{project.id}/export/{endpoint}",
                json={"output_dir": str(tmp_path), "include_frames": False},
            )
            assert resp.status_code == 400, endpoint
            assert resp.json()["detail"] == "Could not write to that folder: Permission denied"
    finally:
        tmp_path.chmod(0o755)


# ---------------------------------------------------------------------------
# Which boxes the shared export query reads
# ---------------------------------------------------------------------------


def _video_with_boxes_on_three_frames(db, deployment):
    """A video whose one track has its card on frame 3 and a sibling box on
    frame 7, plus an untracked verified box on frame 9 (a pre-tracking
    leftover that no surface shows)."""
    f = make_file(
        db,
        deployment_id=deployment.id,
        file_type="video",
        file_format="mp4",
        best_frame_number=3,
        observation_type="animal",
    )
    track = make_track(db, file_id=f.id, start_frame=3, end_frame=7,
                       representative_frame_number=3, frame_count=2)
    card = make_detection(db, file_id=f.id, frame_number=3, label="fox", track_id=track.id)
    sibling = make_detection(db, file_id=f.id, frame_number=7, label="fox", track_id=track.id)
    untracked = make_detection(
        db, file_id=f.id, frame_number=9, label="fox", verified=True
    )
    db.commit()
    return f, card, sibling, untracked


def test_the_scoped_query_reads_only_the_cards(db):
    """Every table, the map and Camtrap DP show a video's cards, one per
    track, so the query does not read the rest: reading them only to drop
    them in Python is what ran a 6,000-video export out of memory. The
    sibling frames are the frames table's, read per track."""
    from app.api.crud import export as export_crud

    project, _site, deployment = _build_simple_project(db)
    _f, card, sibling, untracked = _video_with_boxes_on_three_frames(db, deployment)

    ids = {
        det.id
        for sf in export_crud.iter_scoped_files(db, project)
        for det, _tax in sf.detections
    }

    assert ids == {card.id}
    assert sibling.id not in ids and untracked.id not in ids


def test_a_file_whose_boxes_are_all_excluded_keeps_its_files_row(client, db):
    """The species exclusion removes boxes, not files. A photo of only an
    excluded species is listed like any other file, without a species."""
    project, _site, deployment = _build_simple_project(db)
    project.excluded_classes = ["rat"]
    f = make_file(db, deployment_id=deployment.id, observation_type="animal")
    make_detection(db, file_id=f.id, label="rat", confidence=0.9)
    db.commit()

    headers, by_id = _files_rows(client, project.id)

    assert f.id in by_id
    assert _species(headers, by_id[f.id]) == ["", "", ""]
    det = _export(client, project.id, "detections", "csv")
    assert f.id not in det.content.decode("utf-8")


def test_the_exclusion_keeps_boxes_without_a_taxonomy_row(db):
    """An unclassified box has no taxonomy id. The exclusion test must
    read that as "not excluded", not as SQL NULL, which would drop it."""
    from app.api.crud import export as export_crud

    project, _site, deployment = _build_simple_project(db)
    project.excluded_classes = ["rat"]
    f = make_file(db, deployment_id=deployment.id)
    unclassified = make_detection(db, file_id=f.id, label=None, label_taxonomy_id=None)
    labelled = make_detection(db, file_id=f.id, label="fox", label_taxonomy_id=None)
    db.commit()

    ids = {
        det.id
        for sf in export_crud.iter_scoped_files(db, project)
        for det, _tax in sf.detections
    }

    assert ids == {unclassified.id, labelled.id}


def test_spatial_species_totals_add_up_to_the_deployment_total(client, db):
    """Both spatial layers count the same boxes: the cards. Before, the
    species layer counted every frame of a video and could read three
    times the deployment's own number."""
    project, _site, deployment = _build_simple_project(db)
    _video_with_boxes_on_three_frames(db, deployment)

    resp = _export(client, project.id, "spatial", "geojson")
    assert resp.status_code == 200
    features = json.loads(resp.content)["features"]
    deployment_total = sum(
        f["properties"]["detection_count"]
        for f in features
        if f["properties"]["layer"] == "deployments"
    )
    species_total = sum(
        f["properties"]["total_count"]
        for f in features
        if f["properties"]["layer"] == "species_summary"
    )

    assert deployment_total == species_total == 1


def test_camtrap_lists_an_excluded_only_photo_without_calling_it_blank(client, db):
    """A blank observation claims there is no animal. A photo whose only
    box is an excluded species shows one, so it keeps its media row and
    gets no observation at all ("not annotated")."""
    project, _site, deployment = _build_simple_project(db)
    project.excluded_classes = ["rat"]
    rat_photo = make_file(db, deployment_id=deployment.id, observation_type="animal")
    make_detection(db, file_id=rat_photo.id, label="rat", confidence=0.9)
    empty_photo = make_file(db, deployment_id=deployment.id, observation_type="blank")
    db.commit()

    resp = _run_camtrap_dp_export(client, db, project.id)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        media = list(csv.DictReader(io.StringIO(zf.read("media.csv").decode())))
        obs = list(csv.DictReader(io.StringIO(zf.read("observations.csv").decode())))

    assert {m["mediaID"] for m in media} == {rat_photo.id, empty_photo.id}
    by_media = {o["mediaID"]: o for o in obs}
    assert rat_photo.id not in by_media
    assert by_media[empty_photo.id]["observationType"] == "blank"


def test_the_media_threshold_has_no_default(client, db):
    """The copies follow the project's own threshold unless the form says
    otherwise, and only the form knows which. A default here was a second
    opinion: 50% for a project that counts from 20%."""
    project, _site, _deployment = _build_simple_project(db)
    resp = client.post(f"/api/projects/{project.id}/export/media/preview", json={})
    assert resp.status_code == 422
    assert resp.json()["detail"][0]["loc"] == ["body", "media_threshold"]


def test_camtrap_calls_a_video_blank_when_its_only_excluded_box_is_no_card(client, db):
    """"Excluded only" means the exclusion took a row away. A video box
    that sits on no track's representative frame was never a row (a
    leftover of a run from before tracking), so an excluded species on it
    removes nothing and the video is blank like any other without cards."""
    project, _site, deployment = _build_simple_project(db)
    project.excluded_classes = ["rat"]
    clip = make_file(
        db, deployment_id=deployment.id, file_type="video", file_format="mp4",
        observation_type="blank",
    )
    make_detection(db, file_id=clip.id, frame_number=30, label="rat", confidence=0.9)
    db.commit()

    resp = _run_camtrap_dp_export(client, db, project.id)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        obs = list(csv.DictReader(io.StringIO(zf.read("observations.csv").decode())))

    assert [(o["mediaID"], o["observationType"]) for o in obs] == [(clip.id, "blank")]


def test_a_batch_is_capped_by_rows_not_files(monkeypatch):
    """A batch holds its files' boxes too. Capping it by files let a
    thousand all-frames videos (425 boxes each) sit in memory at once, a
    gigabyte for Camtrap DP. Capped by rows, a file with many boxes gets
    a batch of its own and a run of empty files shares one."""
    from app.api.crud import export as export_crud

    monkeypatch.setattr(export_crud, "STREAM_BATCH", 4)

    def scoped(n_boxes):
        return export_crud.ScopedFile(None, None, None, [(None, None)] * n_boxes)

    files = [scoped(0), scoped(0), scoped(10), scoped(1), scoped(0), scoped(3), scoped(0)]
    sizes = [
        [len(f.detections) for f in batch] for batch in export_crud._batched(files)
    ]

    assert sizes == [[0, 0, 10], [1, 0, 3], [0]]


@pytest.mark.parametrize("failure", ["row limit", "error while writing"])
def test_a_refused_xlsx_leaves_no_temp_files(tmp_path, monkeypatch, failure):
    """openpyxl's write-only sheets stream into temp files that it deletes
    only on save(). A workbook that is refused is never saved, so its temp
    files must be removed by us: at the real row limit that is 1.7 GB per
    attempt, and in the backend they outlived a shutdown."""
    temp_dir = tmp_path / "temp"
    temp_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_dir))

    def rows():
        yield [1]
        yield [2]
        if failure == "error while writing":
            raise RuntimeError("database went away")
        yield [3]

    with (
        patch.object(export_formats, "XLSX_MAX_ROWS", 3),
        pytest.raises((export_formats.XlsxRowLimitError, RuntimeError)),
    ):
        export_formats.write_xlsx_multi(
            [("Summary", ["n"], [[0]]), ("Detections", ["n"], rows())],
            tmp_path / "out.xlsx",
        )

    assert list(temp_dir.iterdir()) == []
    assert not (tmp_path / "out.xlsx").exists()


def _only_file(folder: Path) -> str:
    """The name of the one file in ``folder``."""
    (name,) = [p.name for p in folder.iterdir()]
    return name


def test_camtrap_stages_its_files_inside_the_output_folder(client, db, monkeypatch):
    """The package is staged on the drive the user picked, never in the
    system temp folder: a full system drive used to fail the export while
    the chosen folder had room. The staging folder is gone afterwards."""
    from app.workers import camtrap_export_worker

    project, _site, deployment = _build_simple_project(db)
    f = make_file(db, deployment_id=deployment.id)
    make_detection(db, file_id=f.id, label="fox")
    db.commit()

    staged_in: list[Path] = []
    real_stage = camtrap_export_worker._stage_package

    def spy(db_, project_, deployment_ids, staging, on_thumbnail):
        staged_in.append(staging)
        return real_stage(db_, project_, deployment_ids, staging, on_thumbnail)

    monkeypatch.setattr(camtrap_export_worker, "_stage_package", spy)
    resp = _run_camtrap_dp_export(client, db, project.id)

    # The helper also checks the folder holds nothing but the ZIP.
    assert resp.status_code == 200
    (staging,) = staged_in
    assert staging.name.startswith(".addaxai-camtrap-")
    assert (staging.parent / _only_file(staging.parent)).is_file()
    assert not staging.exists()


def test_export_observations_carry_the_max_n_frame_and_times(client, db):
    """Five columns after the count and the two it is made of: the file
    the MaxN was counted on, its frame and the seconds into it (both blank
    for a photo), the wall-clock time it stands for, and when the species
    was first seen in the sequence. A human-only cohort has no AI frame, so
    everything but the first arrival is blank."""
    project, ev = _deer_sequence_with_cohorts(db)
    resp = _export(client, project.id, "observations", "csv")
    headers, *rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    assert headers[headers.index("count") + 1 : headers.index("count") + 3] == [
        "ai_count", "human_count",
    ]
    i = headers.index("human_count")
    assert headers[i + 1 : i + 6] == [
        "max_n_file_id", "max_n_frame", "max_n_offset_seconds", "max_n_time",
        "first_arrival_time",
    ]
    h = {name: j for j, name in enumerate(headers)}
    ai_row, cohort_row = rows
    # Photos: the file and its time, no frame and no offset.
    assert ai_row[h["max_n_file_id"]] == ev.files[0].id
    assert ai_row[h["max_n_frame"]] == "" and ai_row[h["max_n_offset_seconds"]] == ""
    assert ai_row[h["max_n_time"]] != "" and ai_row[h["first_arrival_time"]] != ""
    # The split-off cohort is human-only: nothing about an AI count, same
    # first arrival as the species it belongs to.
    for col in ("max_n_file_id", "max_n_frame", "max_n_offset_seconds", "max_n_time"):
        assert cohort_row[h[col]] == ""
    assert cohort_row[h["first_arrival_time"]] == ai_row[h["first_arrival_time"]]


def test_export_observations_name_the_max_n_file_and_seconds_into_it(client, db):
    """In a sequence of two clips the MaxN frame alone is ambiguous; the row
    names the clip it was counted on and how many seconds into it."""
    from app.api.crud.sequence_observation import calculate_max_n_for_sequence

    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    ev = make_sequence_with_files(
        db, deployment_id=deployment.id, files_verified=[False, False],
        sequence_start_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    first, second = ev.files
    for clip in (first, second):
        clip.file_type, clip.file_format, clip.frame_rate = "video", "mp4", 30.0
    make_video_box(db, file_id=first.id, frame_number=30, confidence=0.9, label="deer")
    for _ in range(2):
        make_video_box(db, file_id=second.id, frame_number=90, confidence=0.9,
                       label="deer")
    db.flush()
    calculate_max_n_for_sequence(db, ev.id, project.counting_threshold)
    db.commit()

    resp = _export(client, project.id, "observations", "csv")
    headers, row = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    h = {name: j for j, name in enumerate(headers)}
    assert row[h["count"]] == "2"
    assert row[h["max_n_file_id"]] == second.id
    assert row[h["max_n_frame"]] == "90"
    assert row[h["max_n_offset_seconds"]] == "3.0"


def test_export_camtrap_dp_writes_one_observation_per_track(client, db):
    """A tracked clip is one media-level observation per track: placed in
    time by the track's own span inside the clip, identified by
    individualID, its representative box as the bbox, its frames as
    tags (the standard has no frame field). The sequence row per species
    says the count is MaxN and where it was made."""
    from app.api.crud.sequence_observation import calculate_max_n_for_sequence
    from tests.conftest import make_track

    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    ev = make_sequence_with_files(
        db,
        deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    video = ev.files[0]
    video.file_type = "video"
    video.file_format = "mp4"
    video.frame_rate = 30.0
    video.best_frame_number = 0
    track = make_track(db, file_id=video.id, track_key=3, start_frame=60, end_frame=300,
                       representative_frame_number=150)
    for frame in (60, 150, 300):
        make_detection(db, file_id=video.id, frame_number=frame, track_id=track.id,
                       category="animal", confidence=0.9, label="deer",
                       bbox_x=0.1, bbox_y=0.1, bbox_width=0.2, bbox_height=0.2)
    db.flush()
    calculate_max_n_for_sequence(db, ev.id, project.counting_threshold)
    db.commit()

    resp = _run_camtrap_dp_export(client, db, project.id)
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        headers, *obs_rows = csv.reader(io.StringIO(zf.read("observations.csv").decode()))
    h = {name: i for i, name in enumerate(headers)}

    media = [r for r in obs_rows if r[h["observationLevel"]] == "media"]
    assert len(media) == 1, "one row per track, not one per box"
    row = media[0]
    assert row[h["observationID"]] == f"obs-ai-{track.id}"
    assert row[h["individualID"]] == f"{video.id}_3"
    assert row[h["count"]] == "1"
    # 60 and 300 frames at 30 fps: two and ten seconds into the clip.
    assert row[h["eventStart"]] == "2024-06-15T09:00:02+00:00"
    assert row[h["eventEnd"]] == "2024-06-15T09:00:10+00:00"
    assert row[h["observationTags"]] == "frameStart:60|frameEnd:300|bboxFrame:150|frameRate:30.0"
    assert row[h["bboxX"]] == "0.1"

    sequence = [r for r in obs_rows if r[h["observationLevel"]] == "event"]
    assert len(sequence) == 1
    assert sequence[0][h["count"]] == "1"
    assert (
        sequence[0][h["observationTags"]]
        == f"countMethod:MaxN|maxnMediaID:{video.id}|maxnFrame:60"
    )


def test_export_detections_csv_carries_the_track_key(client, db):
    """The detections table names which track a video box belongs to,
    by the tracker's own number within the clip; a photo's box has none."""
    from tests.conftest import make_track, make_video_box

    project, _site, deployment = _build_simple_project(db)
    video = make_file(db, deployment_id=deployment.id, file_type="video", file_format="mp4",
                      frame_rate=30.0, best_frame_number=0,
                      captured_at_local=datetime(2024, 6, 15, 9, 0, 0))
    track = make_track(db, file_id=video.id, track_key=7, start_frame=0, end_frame=30,
                       representative_frame_number=30)
    make_detection(db, file_id=video.id, frame_number=0, track_id=track.id, confidence=0.9)
    make_detection(db, file_id=video.id, frame_number=30, track_id=track.id, confidence=0.9)
    make_video_box(db, file_id=video.id, frame_number=90, confidence=0.9)
    # A box a person drew on the clip: a one-frame track keyed -1.
    make_video_box(db, file_id=video.id, frame_number=120, track_key=-1, job_id=None,
                   confidence=1.0, verified=True)
    photo = make_file(db, deployment_id=deployment.id,
                      captured_at_local=datetime(2024, 6, 15, 9, 5, 0))
    make_detection(db, file_id=photo.id, confidence=0.9)
    db.commit()

    resp = _export(client, project.id, "detections", "csv")
    assert resp.status_code == 200
    headers, *rows = csv.reader(io.StringIO(resp.content.decode("utf-8")))
    h = {name: i for i, name in enumerate(headers)}
    by_frame = {r[h["frame_number"]]: r[h["track_id"]] for r in rows}
    # One row per card: the track's representative box, the one-frame
    # track and the drawn box with its negative key, never the sibling on
    # frame 0; the photo's box has no track.
    assert by_frame == {"30": "7", "90": "8", "120": "-1", "": ""}


def test_export_camtrap_dp_names_a_drawn_box_by_its_negative_key(client, db):
    """A box a person drew on a clip is a one-frame track keyed -1; its
    observation carries that key in individualID like any track's, and
    its span is the one frame."""
    from app.api.crud.sequence_observation import calculate_max_n_for_sequence
    from tests.conftest import make_video_box

    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    ev = make_sequence_with_files(
        db,
        deployment_id=deployment.id,
        sequence_start_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    video = ev.files[0]
    video.file_type = "video"
    video.file_format = "mp4"
    video.frame_rate = 30.0
    video.best_frame_number = 0
    make_video_box(db, file_id=video.id, frame_number=90, track_key=-1, job_id=None,
                   confidence=1.0, verified=True, category="animal", label="deer",
                   bbox_x=0.1, bbox_y=0.1, bbox_width=0.2, bbox_height=0.2)
    db.flush()
    calculate_max_n_for_sequence(db, ev.id, project.counting_threshold)
    db.commit()

    resp = _run_camtrap_dp_export(client, db, project.id)
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        headers, *obs_rows = csv.reader(io.StringIO(zf.read("observations.csv").decode()))
    h = {name: i for i, name in enumerate(headers)}

    media = [r for r in obs_rows if r[h["observationLevel"]] == "media"]
    assert [r[h["individualID"]] for r in media] == [f"{video.id}_-1"]
    assert media[0][h["observationTags"]] == "frameStart:90|frameEnd:90|bboxFrame:90|frameRate:30.0"


def test_a_marine_detection_exports_its_species_not_its_category(db):
    """`_species_label` returned the category for anything that was not
    "animal", so a blacktip on an elasmobranch box exported as
    "elasmobranch" and its scientific name came out empty."""
    from app.api.crud.export import _scientific_name, _species_label
    from app.models import Detection, LabelTaxonomy

    tax = LabelTaxonomy(
        id=str(uuid.uuid4()),
        classification_model_id="TEST-MODEL",
        name="blacktip",
        level="species",
        taxon_class="chondrichthyes",
        taxon_genus="carcharhinus",
        taxon_species="limbatus",
        scientific_name="C. limbatus",
        common_name="Blacktip",
    )
    shark = Detection(
        id=str(uuid.uuid4()),
        file_id="f",
        category="elasmobranch",
        confidence=0.9,
        label="blacktip",
        scientific_name="C. limbatus",
    )
    person = Detection(
        id=str(uuid.uuid4()),
        file_id="f",
        category="person",
        confidence=0.9,
    )

    assert _species_label(shark, tax) == "C. limbatus"
    # Exports spell the binomial out (`_export_scientific_name`).
    assert _scientific_name(shark, tax) == "Carcharhinus limbatus"
    # A person box has no species and still reads as its category.
    assert _species_label(person, None) == "person"
    assert _scientific_name(person, None) == ""


# ---------------------------------------------------------------------------
# Tracks: the span on the Detections row, every frame in the Frames table
# ---------------------------------------------------------------------------


def _tracked_clip(db, deployment, *, frame_rate: float | None = 30.0, label: str = "deer"):
    """A clip with one track of three boxes on frames 60, 150 and 300,
    its card on 150. Returns (video, track)."""
    video = make_file(db, deployment_id=deployment.id, file_type="video", file_format="mp4",
                      frame_rate=frame_rate, best_frame_number=0,
                      captured_at_local=datetime(2024, 6, 15, 9, 0, 0))
    track = make_track(db, file_id=video.id, track_key=3, start_frame=60, end_frame=300,
                       representative_frame_number=150)
    for frame in (60, 150, 300):
        make_detection(db, file_id=video.id, frame_number=frame, track_id=track.id,
                       category="animal", confidence=0.9, label=label,
                       bbox_x=0.1, bbox_y=0.1, bbox_width=0.2, bbox_height=0.2)
    return video, track


def _csv(
    client, project_id: str, table: str, deployment_ids: list[str] | None = None
) -> tuple[dict[str, int], list[list[str]]]:
    resp = _export(client, project_id, table, "csv", deployment_ids)
    assert resp.status_code == 200, resp.text
    headers, *rows = csv.reader(io.StringIO(resp.content.decode("utf-8")))
    return {name: i for i, name in enumerate(headers)}, rows


def test_detections_export_carries_the_track_span_after_track_id(client, db):
    """A card's row says when its animal was on screen: first and last
    frame of the track, how many frames hold a box, the two times and
    the seconds between them, right after `track_id`."""
    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    _tracked_clip(db, deployment)
    db.commit()

    h, rows = _csv(client, project.id, "detections")
    names = sorted(h, key=h.get)
    i = names.index("track_id")
    assert names[i + 1 : i + 8] == [
        "track_start_frame", "track_end_frame", "track_frame_count",
        "track_start_time", "track_end_time", "track_duration_seconds", "bbox_x",
    ]
    (row,) = rows
    assert row[h["frame_number"]] == "150"
    assert row[h["track_start_frame"]] == "60"
    assert row[h["track_end_frame"]] == "300"
    assert row[h["track_frame_count"]] == "3"
    # 60 and 300 frames at 30 fps: two and ten seconds into the clip.
    assert row[h["track_start_time"]] == "2024-06-15T09:00:02+00:00"
    assert row[h["track_end_time"]] == "2024-06-15T09:00:10+00:00"
    assert row[h["track_duration_seconds"]] == "8.0"


def test_detections_export_span_has_no_duration_when_the_clip_has_no_frame_rate(client, db):
    """A clip analysed before frame rates were stored cannot turn frames
    into seconds: the duration is blank, never a guess, and the times
    fall back to the clip's own, as everywhere frame_time is used."""
    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    _tracked_clip(db, deployment, frame_rate=None)
    db.commit()

    h, (row,) = _csv(client, project.id, "detections")
    assert row[h["track_start_frame"]] == "60"
    assert row[h["track_duration_seconds"]] == ""
    assert row[h["track_start_time"]] == row[h["track_end_time"]] == "2024-06-15T09:00:00+00:00"


def test_frames_export_writes_every_frame_of_a_track_and_marks_the_card(client, db):
    """One row per box of the track, in frame order, with the frame's time,
    its seconds into the clip, and `is_representative` on the box the Detections
    table shows. Same label and box columns as that table."""
    from app.api.crud.export import FRAMES_HEADERS

    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    video, _track = _tracked_clip(db, deployment)
    db.commit()

    h, rows = _csv(client, project.id, "frames")
    assert sorted(h, key=h.get) == FRAMES_HEADERS
    assert [r[h["frame_number"]] for r in rows] == ["60", "150", "300"]
    assert {r[h["track_id"]] for r in rows} == {"3"}
    assert {r[h["file_id"]] for r in rows} == {video.id}
    assert [r[h["is_representative"]] for r in rows] == ["FALSE", "TRUE", "FALSE"]
    assert [r[h["frame_offset_seconds"]] for r in rows] == ["2.0", "5.0", "10.0"]
    assert rows[1][h["frame_time"]] == "2024-06-15T09:00:05+00:00"
    assert {r[h["classification_label"]] for r in rows} == {"deer"}

    # The Detections row of that track counts exactly these rows.
    dh, (card,) = _csv(client, project.id, "detections")
    assert int(card[dh["track_frame_count"]]) == len(rows)
    assert card[dh["detection_id"]] == rows[1][h["detection_id"]]


def test_frames_export_follows_the_card_not_the_frame(client, db):
    """One gate, the player's: a track is in or out by its card. A weak
    frame of a track whose card passes is in; every frame of a track
    whose card does not pass is out, however strong."""
    project, _site, deployment = _build_simple_project(db, timezone="UTC",
                                                       counting_threshold=0.5)
    video = make_file(db, deployment_id=deployment.id, file_type="video", file_format="mp4",
                      frame_rate=30.0, captured_at_local=datetime(2024, 6, 15, 9, 0, 0))
    kept = make_track(db, file_id=video.id, track_key=1, start_frame=0, end_frame=30,
                      representative_frame_number=30)
    make_detection(db, file_id=video.id, frame_number=0, track_id=kept.id, confidence=0.2)
    make_detection(db, file_id=video.id, frame_number=30, track_id=kept.id, confidence=0.9)
    dropped = make_track(db, file_id=video.id, track_key=2, start_frame=0, end_frame=30,
                         representative_frame_number=0)
    make_detection(db, file_id=video.id, frame_number=0, track_id=dropped.id, confidence=0.3)
    make_detection(db, file_id=video.id, frame_number=30, track_id=dropped.id, confidence=0.9)
    db.commit()

    h, rows = _csv(client, project.id, "frames")
    assert [(r[h["track_id"]], r[h["frame_number"]]) for r in rows] == [("1", "0"), ("1", "30")]


def test_frames_export_leaves_out_untracked_boxes_and_photos(client, db):
    """Untracked video boxes are visible nowhere, so they are in no
    table; a photo's boxes are complete in the Detections table and have
    no frames."""
    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    video, _track = _tracked_clip(db, deployment)
    make_detection(db, file_id=video.id, frame_number=7, confidence=0.95, label="fox")
    photo = make_file(db, deployment_id=deployment.id,
                      captured_at_local=datetime(2024, 6, 15, 9, 5, 0))
    make_detection(db, file_id=photo.id, confidence=0.9, label="deer")
    db.commit()

    h, rows = _csv(client, project.id, "frames")
    assert {r[h["file_id"]] for r in rows} == {video.id}
    assert "7" not in {r[h["frame_number"]] for r in rows}
    assert len(rows) == 3


def test_frames_export_keeps_the_frames_of_a_rejected_track(client, db):
    """A track a person marked false keeps its Detections row as the
    record, so its frames stay too, all carrying the rejection."""
    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    video, track = _tracked_clip(db, deployment, label="false detection")
    for det in video.detections:
        det.verified = True
    db.commit()

    h, rows = _csv(client, project.id, "frames")
    assert len(rows) == 3
    assert {r[h["classification_label"]] for r in rows} == {"false detection"}


def test_frames_export_respects_excluded_classes_and_deployment_scope(client, db):
    """The frames come from the same scope as every other table: an
    excluded species is gone, and a deployment filter narrows it."""
    project, site, deployment = _build_simple_project(db, timezone="UTC")
    _tracked_clip(db, deployment, label="deer")
    other = make_deployment(db, site_id=site.id, start_date_local=date(2024, 6, 1))
    fox_clip, _ = _tracked_clip(db, other, label="fox")
    db.commit()

    h, rows = _csv(client, project.id, "frames", [other.id])
    assert {r[h["file_id"]] for r in rows} == {fox_clip.id}

    project.excluded_classes = ["deer"]
    db.commit()
    h, rows = _csv(client, project.id, "frames")
    assert {r[h["classification_label"]] for r in rows} == {"fox"}


def test_frames_export_writes_a_tsv_file_and_an_xlsx_sheet(client, db):
    """Asked for, the Frames table is a file next to the other five in
    CSV and TSV, and the last sheet in XLSX. A Frames sheet past Excel's
    row limit is refused by the shared guard, like any other sheet."""
    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    _tracked_clip(db, deployment)
    db.commit()

    resp = _export(client, project.id, "frames", "tsv")
    assert resp.status_code == 200
    lines = resp.content.decode("utf-8").splitlines()
    assert lines[0].split("\t")[0] == "detection_id"
    assert len(lines) == 4

    resp = _export(client, project.id, "detections", "xlsx")
    assert resp.status_code == 200
    from openpyxl import load_workbook

    sheets = load_workbook(io.BytesIO(resp.content), read_only=True).sheetnames
    assert sheets[-1] == "Frames" and "Detections" in sheets


def test_files_export_lists_every_label_sorted_and_pipe_separated(client, db):
    """`all_labels` names everything on the file, not only the strongest
    box: distinct, sorted, joined by `|`, named as the Summary names its
    rows (a box without a species by its category). A rejected box is
    not something that was found. An empty file reads blank."""
    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    mixed = make_file(db, deployment_id=deployment.id,
                      captured_at_local=datetime(2024, 6, 15, 9, 0, 0))
    make_detection(db, file_id=mixed.id, category="animal", confidence=0.9, label="red deer")
    make_detection(db, file_id=mixed.id, category="animal", confidence=0.8, label="red deer")
    make_detection(db, file_id=mixed.id, category="animal", confidence=0.7, label="badger")
    make_detection(db, file_id=mixed.id, category="person", confidence=0.95)
    make_detection(db, file_id=mixed.id, category="animal", confidence=0.9,
                   label="false detection", verified=True)
    empty = make_file(db, deployment_id=deployment.id, observation_type="blank",
                      captured_at_local=datetime(2024, 6, 15, 10, 0, 0))
    db.commit()

    h, rows = _csv(client, project.id, "files")
    names = sorted(h, key=h.get)
    assert names[names.index("all_labels") - 1] == "common_name"
    by_file = {r[h["file_id"]]: r[h["all_labels"]] for r in rows}
    assert by_file == {mixed.id: "badger|person|red deer", empty.id: ""}


def test_files_export_lists_every_tracked_species_of_a_clip(client, db):
    """Jamie's case: a clip whose strongest card is a vehicle still names
    the bird that crossed it on another frame."""
    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    clip = make_file(db, deployment_id=deployment.id, file_type="video", file_format="mp4",
                     frame_rate=3.0, best_frame_number=0,
                     captured_at_local=datetime(2024, 6, 15, 9, 0, 0))
    make_video_box(db, file_id=clip.id, frame_number=0, category="vehicle", confidence=0.95)
    make_video_box(db, file_id=clip.id, frame_number=40, category="animal",
                   confidence=0.6, label="buzzard")
    db.commit()

    h, (row,) = _csv(client, project.id, "files")
    # The species block still describes the strongest card, the vehicle.
    assert row[h["detection_confidence"]] == "0.95"
    assert row[h["classification_label"]] == ""
    assert row[h["all_labels"]] == "buzzard|vehicle"


def test_scoped_rows_do_not_load_the_clip_frame_list(db):
    """`File.frames_processed` is a clip's whole sampled frame list, joined
    onto every card row. No table reads it, so the shared scope defers it,
    as it does the EXIF blob: loading it per row took a marine project of
    11,699 cards to 3.7 GB. Reading it still works, lazily."""
    from sqlalchemy import inspect

    from app.api.crud.export import iter_scoped_files

    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    video, _track = _tracked_clip(db, deployment)
    video.frames_processed = list(range(0, 301, 10))
    db.commit()
    db.expire_all()

    clip = next(iter_scoped_files(db, project)).file
    unloaded = inspect(clip).unloaded
    assert "frames_processed" in unloaded and "exif_data" in unloaded
    assert clip.frames_processed[-1] == 300


def test_frames_export_is_left_out_when_the_scope_holds_no_video(client, db):
    """No video, no frames: the export writes no frames file instead of a
    header-only one. A video without a single track in scope still gets
    its header, since frames could exist."""
    project, site, deployment = _build_simple_project(db, timezone="UTC")
    photo = make_file(db, deployment_id=deployment.id)
    make_detection(db, file_id=photo.id, confidence=0.9, label="deer")
    db.commit()

    def written(include_frames: bool = True, fmt: str = "csv") -> list[str]:
        out = tempfile.mkdtemp()
        resp = client.post(
            f"/api/projects/{project.id}/export/tables",
            json={"output_dir": out, "format": fmt, "include_frames": include_frames},
        )
        assert resp.status_code == 200, resp.text
        return resp.json()["files"]

    assert not any(n.startswith("frames-") for n in written())

    make_file(db, deployment_id=deployment.id, file_type="video", file_format="mp4")
    db.commit()
    assert any(n.startswith("frames-") for n in written())
    # Opt-in: off, a video scope gets the five tables and no frames file.
    assert len(written(include_frames=False)) == 5
    assert any(n.startswith("frames-") for n in written(fmt="tsv"))
    # XLSX carries it as a sheet when asked, in the one workbook.
    from openpyxl import load_workbook

    [book] = written(fmt="xlsx")
    assert book.startswith("spreadsheet-")
    out = tempfile.mkdtemp()
    client.post(
        f"/api/projects/{project.id}/export/tables",
        json={"output_dir": out, "format": "xlsx", "include_frames": True},
    )
    [name] = os.listdir(out)
    wb = load_workbook(Path(out) / name, read_only=True)
    assert wb.sheetnames[-1] == "Frames"
    out = tempfile.mkdtemp()
    client.post(
        f"/api/projects/{project.id}/export/tables",
        json={"output_dir": out, "format": "xlsx", "include_frames": False},
    )
    [name] = os.listdir(out)
    assert "Frames" not in load_workbook(Path(out) / name, read_only=True).sheetnames
    h, rows = _csv(client, project.id, "frames")
    assert next(iter(h)) == "detection_id" and rows == []


def test_frames_export_survives_a_clip_with_more_tracks_than_sql_parameters(db):
    """A long underwater clip holds thousands of tracks. Older SQLite
    builds allow 999 bound parameters, so the tracks in scope must not
    be sent as one IN list; here the limit is lowered to that and a clip
    of 1,000 tracks still exports every box."""
    import sqlite3

    from app.api.crud.export import iter_frames_rows

    project, _site, deployment = _build_simple_project(db, timezone="UTC")
    video = make_file(db, deployment_id=deployment.id, file_type="video", file_format="mp4",
                      frame_rate=30.0, captured_at_local=datetime(2024, 6, 15, 9, 0, 0))
    for key in range(1, 1001):
        track = make_track(db, file_id=video.id, track_key=key, start_frame=key,
                           end_frame=key + 1, representative_frame_number=key, frame_count=2)
        make_detection(db, file_id=video.id, frame_number=key, track_id=track.id,
                       confidence=0.9, label="fish")
        make_detection(db, file_id=video.id, frame_number=key + 1, track_id=track.id,
                       confidence=0.2, label="fish")
    db.commit()

    raw = db.connection().connection.driver_connection
    before = raw.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)
    raw.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
    try:
        rows = list(iter_frames_rows(db, project))
    finally:
        raw.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, before)
    assert len(rows) == 2000


def test_a_fish_without_a_species_is_named_in_the_tables(client, db):
    """A box from an underwater detector carries its class's names, as a
    MegaDetector "Animal" does, instead of blank name columns."""
    project, _site, deployment = _build_simple_project(db)
    f = make_file(db, deployment_id=deployment.id)
    make_detection(db, file_id=f.id, confidence=0.9, category="fish")
    db.commit()

    (row,) = _detection_rows(client, project.id)
    assert (row["detection_category"], row["scientific_name"], row["common_name"]) == (
        "fish", "Fish", "Fish",
    )
    summary = _summary_rows(client, project.id)
    assert summary[("fish", "")]["scientific_name"] == "Fish"


def test_the_tables_export_asks_whether_to_include_frames(client, db, tmp_path):
    """No default: a client that does not say is refused, not guessed for."""
    project, _site, _deployment = _build_simple_project(db, timezone="UTC")
    db.commit()

    resp = client.post(
        f"/api/projects/{project.id}/export/tables",
        json={"output_dir": str(tmp_path), "format": "csv"},
    )

    assert resp.status_code == 422
