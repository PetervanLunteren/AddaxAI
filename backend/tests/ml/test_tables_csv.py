"""Tests for the tables_csv postprocess output module.

The row schemas live in the ``export_crud`` builders and have their own
coverage there. Here we pin that this wrapper writes all five files
(``addaxai-summary.csv`` + ``addaxai-counts.csv`` + ``addaxai-files.csv``
+ ``addaxai-detections.csv`` + ``addaxai-frames.csv``) at the right
paths, that it trims to the
folder-run column set, and that ``relative_path`` on the files and
detections tables is the file's path under its deployment's source folder.
"""

import csv
from datetime import datetime
from pathlib import Path

import pytest
from sqlalchemy import event

from app.api.crud.export_formats import write_csv, write_xlsx_multi
from app.ml.postprocessing_outputs.tables_csv import (
    COUNTS_FILENAME,
    DETECTIONS_FILENAME,
    FILES_FILENAME,
    FRAMES_FILENAME,
    SUMMARY_FILENAME,
    write_tables_csv,
)
from tests.conftest import (
    make_deployment,
    make_detection,
    make_file,
    make_project,
    make_sequence_with_files,
    make_track,
)


def _write_placeholder(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return str(path)



def test_writes_the_tables_at_canonical_paths(db, tmp_path):
    project = make_project(db, name="csv-basic")
    dep = make_deployment(db, project_id=project.id)
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=_write_placeholder(tmp_path / "src" / "IMG.jpg"),
        observation_type="animal",
    )
    make_detection(
        db,
        file_id=file.id,
        category="animal",
        confidence=0.9,
        label="dog",
        bbox_x=0.1,
        bbox_y=0.1,
        bbox_width=0.2,
        bbox_height=0.2,
    )

    target = tmp_path / "out"
    result = write_tables_csv(db, project.id, target, include_frames=True)

    # Summary + counts + files + detections: a folder run has no
    # deployments table (no sites, one synthetic deployment).
    assert (target / SUMMARY_FILENAME).is_file()
    assert (target / COUNTS_FILENAME).is_file()
    assert (target / FILES_FILENAME).is_file()
    assert (target / DETECTIONS_FILENAME).is_file()
    assert (target / DETECTIONS_FILENAME).stat().st_size > 0
    # A photo-only run has no frames to list, so no frames file at all.
    assert not (target / FRAMES_FILENAME).exists()
    assert len(result.output_paths) == 4
    assert not (target / "addaxai-deployments.csv").exists()

    with open(target / SUMMARY_FILENAME, newline="") as f:
        summary = list(csv.DictReader(f))
    assert [r["classification_label"] for r in summary] == ["dog"]
    assert summary[0]["n_images"] == "1"
    assert summary[0]["n_detections"] == "1"
    # The two count columns stay: they are read off the Counts table the
    # run writes beside this one.
    assert set(summary[0]) >= {
        "n_images", "n_videos", "n_detections", "n_events", "n_individuals",
    }


def test_tables_escape_text_a_spreadsheet_would_run(db, tmp_path):
    """A label written like a formula opens as text: it gets a ' in front."""
    project = make_project(db, name="csv-formula")
    dep = make_deployment(db, project_id=project.id)
    file = make_file(db, deployment_id=dep.id, observation_type="animal")
    make_detection(db, file_id=file.id, category="animal", confidence=0.9, label="=dog")

    target = tmp_path / "out"
    write_tables_csv(db, project.id, target, include_frames=True)

    with open(target / SUMMARY_FILENAME, newline="") as f:
        summary = list(csv.DictReader(f))
    assert [r["classification_label"] for r in summary] == ["'=dog"]


def test_counts_table_has_one_row_per_observation_without_deployment_id(
    db, tmp_path
):
    """The Counts table carries the number a person confirmed on the Counts
    step (else the AI's MaxN), one row per species per sequence, trimmed like
    the other tables."""
    from app.api.crud.sequence_observation import calculate_max_n_for_sequence
    from app.models import SequenceObservation

    project = make_project(db, name="csv-counts")
    dep = make_deployment(db, project_id=project.id)
    ev = make_sequence_with_files(
        db,
        deployment_id=dep.id,
        sequence_start_local=datetime(2024, 6, 15, 9, 0, 0),
    )
    make_detection(db, file_id=ev.files[0].id, confidence=0.9, label="deer")
    calculate_max_n_for_sequence(db, ev.id, project.counting_threshold)
    db.flush()
    obs = db.query(SequenceObservation).filter_by(sequence_id=ev.id).one()
    obs.human_count = 3
    db.commit()

    target = tmp_path / "out"
    write_tables_csv(db, project.id, target, include_frames=True)

    with open(target / COUNTS_FILENAME, newline="") as f:
        counts = list(csv.DictReader(f))
    assert len(counts) == 1
    assert counts[0]["sequence_id"] == ev.id
    assert counts[0]["classification_label"] == "deer"
    assert counts[0]["count"] == "3"
    assert "deployment_id" not in counts[0]


def test_folder_run_headers_omit_deployment_id_and_notes(db, tmp_path):
    """A folder run has one synthetic deployment and never writes notes,
    so neither column carries information. `sequence_id` stays: it is the
    only thing saying which files share a burst."""
    project = make_project(db, name="csv-headers")
    dep = make_deployment(db, project_id=project.id)
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=_write_placeholder(tmp_path / "src" / "IMG.jpg"),
        observation_type="animal",
    )
    make_detection(
        db,
        file_id=file.id,
        category="animal",
        confidence=0.9,
        label="dog",
        bbox_x=0.1,
        bbox_y=0.1,
        bbox_width=0.2,
        bbox_height=0.2,
    )

    target = tmp_path / "out"
    write_tables_csv(db, project.id, target, include_frames=True)

    files_headers = (
        (target / FILES_FILENAME).read_text().splitlines()[0].split(",")
    )
    det_headers = (
        (target / DETECTIONS_FILENAME).read_text().splitlines()[0].split(",")
    )
    for headers in (files_headers, det_headers):
        # The site and deployment part of the context block goes with
        # deployment_id: a folder run has no site and one deployment.
        for name in (
            "deployment_id", "notes",
            "site_name", "latitude", "longitude", "site_tags",
            "deployment_start", "deployment_end", "deployment_tags",
            "trap_nights",
        ):
            assert name not in headers
        # The sequence part stays: it is what says which files share a burst.
        for name in ("file_id", "sequence_id", "sequence_start", "sequence_end"):
            assert name in headers

    assert "detection_id" in det_headers
    assert "relative_path" in files_headers
    assert "relative_path" in det_headers

    # The camera EXIF columns survive the folder-run trim: they are file
    # metadata, not projects-only structure.
    for name in (
        "camera_make",
        "camera_model",
        "ambient_temperature",
        "camera_serial",
    ):
        assert name in files_headers


def test_folder_run_files_table_keeps_the_species_columns(db, tmp_path):
    """A folder run's whole point is "what is in my folder", so the one label
    per file has to survive the folder-run column trim. `folder_run_table`
    drops by name, so this only breaks if someone adds them to OMITTED_COLUMNS."""
    project = make_project(db, name="csv-species")
    dep = make_deployment(db, project_id=project.id)
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=_write_placeholder(tmp_path / "src" / "IMG.jpg"),
        observation_type="animal",
    )
    make_detection(
        db,
        file_id=file.id,
        category="animal",
        confidence=0.9,
        label="red fox",
        scientific_name="Vulpes vulpes",
        common_name="Red fox",
    )

    target = tmp_path / "out"
    write_tables_csv(db, project.id, target, include_frames=True)

    with open(target / FILES_FILENAME, newline="", encoding="utf-8") as f:
        headers, row = list(csv.reader(f))

    species = [
        row[headers.index(name)]
        for name in ("classification_label", "scientific_name", "common_name")
    ]
    assert species == ["red fox", "Vulpes vulpes", "Red fox"]
    assert row[headers.index("observation_type")] == "animal"
    # The five ranks come along too, so a folder run can be grouped by family
    # or order without joining anything.
    for rank in (
        "taxon_class",
        "taxon_order",
        "taxon_family",
        "taxon_genus",
        "taxon_species",
    ):
        assert rank in headers
    # Both confidences survive the folder-run column trim too, each still
    # paired with what it scores.
    obs = headers.index("observation_type")
    assert headers[obs : obs + 4] == [
        "observation_type",
        "detection_confidence",
        "classification_label",
        "classification_confidence",
    ]
    assert row[headers.index("detection_confidence")] == "0.9"


def test_projects_mode_builders_keep_every_column(db, tmp_path):
    """The trimming lives in the folder-run writers, never in the shared
    builders. Pinned so a future edit cannot silently narrow the
    projects Export page."""
    from app.api.crud import export as export_crud

    project = make_project(db, name="csv-projects-untouched")
    dep = make_deployment(db, project_id=project.id)
    make_file(
        db,
        deployment_id=dep.id,
        file_path=_write_placeholder(tmp_path / "src" / "IMG.jpg"),
        observation_type="animal",
    )

    files_headers, _rows = export_crud.build_files_rows(db, project)
    det_headers, _det_rows = export_crud.build_detection_rows(db, project)

    assert "deployment_id" in files_headers
    assert "notes" in files_headers
    assert "deployment_id" in det_headers


def test_sequence_id_is_blank_for_unclustered_files(db, tmp_path):
    """A file with no sequence carries a blank sequence_id, never its own file
    id. Pinned here too because the folder-run CSVs are the artifact a
    user actually joins on."""
    project = make_project(db, name="csv-no-sequence")
    dep = make_deployment(db, project_id=project.id)
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=_write_placeholder(tmp_path / "src" / "IMG.jpg"),
        observation_type="animal",
    )
    make_detection(db, file_id=file.id, category="animal", confidence=0.9)

    target = tmp_path / "out"
    write_tables_csv(db, project.id, target, include_frames=True)

    for filename in (FILES_FILENAME, DETECTIONS_FILENAME):
        lines = (target / filename).read_text().splitlines()
        headers = lines[0].split(",")
        row = lines[1].split(",")
        sequence_idx = headers.index("sequence_id")
        file_idx = headers.index("file_id")

        assert row[file_idx] != "", filename
        assert row[sequence_idx] == "", filename


def test_sequence_id_carries_the_real_sequence_id_when_clustered(db, tmp_path):
    """A clustered file reports its actual sequence id in both tables, so
    the two folder-run CSVs group consistently on sequence_id."""
    from app.models import File
    from tests.conftest import make_sequence_with_files

    project = make_project(db, name="csv-with-sequence")
    dep = make_deployment(db, project_id=project.id)
    sequence = make_sequence_with_files(
        db,
        deployment_id=dep.id,
        sequence_start_local=datetime(2024, 6, 1, 12, 0, 0),
    )
    clustered = db.query(File).filter(File.deployment_id == dep.id).one()
    clustered.file_path = _write_placeholder(tmp_path / "src" / "IMG.jpg")
    make_detection(db, file_id=clustered.id, category="animal", confidence=0.9)
    db.commit()

    target = tmp_path / "out"
    write_tables_csv(db, project.id, target, include_frames=True)

    for filename in (FILES_FILENAME, DETECTIONS_FILENAME):
        lines = (target / filename).read_text().splitlines()
        headers = lines[0].split(",")
        row = lines[1].split(",")
        assert row[headers.index("sequence_id")] == sequence.id, filename


def test_row_count_totals_all_tables(db, tmp_path):
    """Two files, each with one detection of its own species. Total
    row_count = 2 summary rows + 2 files + 2 detections."""
    project = make_project(db, name="csv-rows")
    dep = make_deployment(db, project_id=project.id)
    for n, label in enumerate(["dog", "cat"]):
        file = make_file(
            db,
            deployment_id=dep.id,
            file_path=_write_placeholder(tmp_path / "src" / f"IMG_{n}.jpg"),
            observation_type="animal",
        )
        make_detection(
            db,
            file_id=file.id,
            category="animal",
            confidence=0.9,
            label=label,
            bbox_x=0.1,
            bbox_y=0.1,
            bbox_width=0.2,
            bbox_height=0.2,
        )

    target = tmp_path / "out"
    result = write_tables_csv(db, project.id, target, include_frames=True)

    assert result.row_count == 6


def _relative_paths(target: Path, filename: str) -> set[str]:
    with open(target / filename, newline="") as f:
        return {r["relative_path"] for r in csv.DictReader(f)}


def test_relative_path_is_relative_to_deployment_folder(db, tmp_path):
    """relative_path on the files and detections tables is the file's path
    under its deployment's source folder. Both tables, so a reader of
    either can find the photo without a join."""
    project = make_project(db, name="csv-relpath")
    dep = make_deployment(
        db, project_id=project.id, folder_path=str(tmp_path / "CameraA"),
    )
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "CameraA" / "sub" / "IMG.jpg"),
        observation_type="animal",
    )
    make_detection(
        db, file_id=file.id, category="animal", confidence=0.9, label="dog",
        bbox_x=0.1, bbox_y=0.1, bbox_width=0.2, bbox_height=0.2,
    )

    target = tmp_path / "out"
    write_tables_csv(db, project.id, target, include_frames=True)

    assert _relative_paths(target, FILES_FILENAME) == {"sub/IMG.jpg"}
    assert _relative_paths(target, DETECTIONS_FILENAME) == {"sub/IMG.jpg"}


def test_relative_path_falls_back_to_filename(db, tmp_path):
    """When the deployment has no source folder, relative_path is the
    bare filename, on both tables."""
    project = make_project(db, name="csv-relpath-fallback")
    dep = make_deployment(db, project_id=project.id, folder_path=None)
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "anywhere" / "IMG.jpg"),
        observation_type="animal",
    )
    make_detection(
        db, file_id=file.id, category="animal", confidence=0.9, label="dog",
        bbox_x=0.1, bbox_y=0.1, bbox_width=0.2, bbox_height=0.2,
    )

    target = tmp_path / "out"
    write_tables_csv(db, project.id, target, include_frames=True)

    assert _relative_paths(target, FILES_FILENAME) == {"IMG.jpg"}
    assert _relative_paths(target, DETECTIONS_FILENAME) == {"IMG.jpg"}


def test_unknown_project_raises(db, tmp_path):
    with pytest.raises(ValueError, match="not found"):
        write_tables_csv(db, "no-such-id", tmp_path / "out", include_frames=True)


def test_detections_export_honours_project_threshold(db, tmp_path):
    """The folder-run tables honour the counting threshold, the same rule
    projects mode uses, so the spreadsheet holds what the Labels step
    showed and the user could correct.

    This reverses an earlier decision (the tables used to be the complete
    record and ignored the threshold). It was reversed because the two
    sheets disagreed with each other and with the app: addaxai-files.csv
    was thresholded while addaxai-detections.csv beside it was not, and
    users read the extra rows as species the app had hidden from them.
    addaxai-recognitions.json is the complete record now.

    The verified override still applies: a human decision outranks the
    score, so a box someone checked survives however low it scored."""
    project = make_project(db, name="csv-complete", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=_write_placeholder(tmp_path / "src" / "IMG_LOW.jpg"),
        observation_type="animal",
    )
    make_detection(
        db, file_id=file.id, category="animal", confidence=0.12,
        label="cat", verified=False,
        bbox_x=0.1, bbox_y=0.1, bbox_width=0.2, bbox_height=0.2,
    )
    make_detection(
        db, file_id=file.id, category="animal", confidence=0.11,
        label="badger", verified=True,
        bbox_x=0.5, bbox_y=0.5, bbox_width=0.2, bbox_height=0.2,
    )

    target = tmp_path / "out"
    write_tables_csv(db, project.id, target, include_frames=True)

    # Parse the label column rather than searching the raw text: "cat" is
    # a substring of the "classification_label" header.
    with open(target / DETECTIONS_FILENAME, newline="") as f:
        labels = {r["classification_label"] for r in csv.DictReader(f)}
    assert labels == {"badger"}


def test_frames_table_has_one_row_per_box_and_counts_toward_row_count(db, tmp_path):
    """A clip with one track of three boxes: one Detections row (the
    card), three Frames rows, the folder-run columns trimmed the same
    way, and every row counted in row_count."""
    project = make_project(db, name="csv-frames")
    dep = make_deployment(db, project_id=project.id)
    clip = make_file(
        db,
        deployment_id=dep.id,
        file_path=_write_placeholder(tmp_path / "src" / "CLIP.mp4"),
        file_type="video",
        file_format="mp4",
        frame_rate=30.0,
        best_frame_number=0,
        observation_type="animal",
    )
    track = make_track(db, file_id=clip.id, track_key=4, start_frame=0, end_frame=60,
                       representative_frame_number=30)
    for frame in (0, 30, 60):
        make_detection(db, file_id=clip.id, frame_number=frame, track_id=track.id,
                       category="animal", confidence=0.9, label="dog",
                       bbox_x=0.1, bbox_y=0.1, bbox_width=0.2, bbox_height=0.2)

    target = tmp_path / "out"
    result = write_tables_csv(db, project.id, target, include_frames=True)

    with open(target / FRAMES_FILENAME, newline="") as f:
        frames = list(csv.DictReader(f))
    with open(target / DETECTIONS_FILENAME, newline="") as f:
        detections = list(csv.DictReader(f))
    assert [r["frame_number"] for r in frames] == ["0", "30", "60"]
    assert [r["is_representative"] for r in frames] == ["FALSE", "TRUE", "FALSE"]
    assert len(detections) == 1
    assert detections[0]["track_frame_count"] == "3"
    assert "deployment_id" not in frames[0] and "notes" not in frames[0]
    assert len(result.output_paths) == 5
    # 1 summary + 0 counts (no sequence) + 1 file + 1 detection + 3 frames.
    assert result.row_count == 6

    # Off, the same run writes no frames file and counts no frame rows.
    (target / FRAMES_FILENAME).unlink()
    without = write_tables_csv(db, project.id, target, include_frames=False)
    assert not (target / FRAMES_FILENAME).exists()
    assert len(without.output_paths) == 4
    assert without.row_count == 3


def test_tsv_writes_the_same_tables_tab_separated(db, tmp_path):
    """``file_format="tsv"``: the same five tables with the same cells as
    the CSV write of the same run, tab-separated, in ``.tsv`` files."""
    project = make_project(db, name="tsv-basic")
    dep = make_deployment(db, project_id=project.id)
    clip = make_file(
        db,
        deployment_id=dep.id,
        file_path=_write_placeholder(tmp_path / "src" / "CLIP.mp4"),
        file_type="video",
        file_format="mp4",
        frame_rate=30.0,
        best_frame_number=0,
        observation_type="animal",
    )
    track = make_track(db, file_id=clip.id, track_key=4, start_frame=0, end_frame=30,
                       representative_frame_number=0)
    for frame in (0, 30):
        make_detection(db, file_id=clip.id, frame_number=frame, track_id=track.id,
                       category="animal", confidence=0.9, label="dog",
                       bbox_x=0.1, bbox_y=0.1, bbox_width=0.2, bbox_height=0.2)

    as_csv = write_tables_csv(db, project.id, tmp_path / "csv", include_frames=True)
    as_tsv = write_tables_csv(
        db, project.id, tmp_path / "tsv", include_frames=True, file_format="tsv"
    )

    assert as_tsv.row_count == as_csv.row_count
    assert sorted(p.name for p in (tmp_path / "tsv").iterdir()) == [
        "addaxai-counts.tsv",
        "addaxai-detections.tsv",
        "addaxai-files.tsv",
        "addaxai-frames.tsv",
        "addaxai-summary.tsv",
    ]
    for csv_path, tsv_path in zip(as_csv.output_paths, as_tsv.output_paths, strict=True):
        assert Path(tsv_path).name == Path(csv_path).with_suffix(".tsv").name
        with open(csv_path, newline="", encoding="utf-8") as f:
            csv_rows = list(csv.reader(f))
        with open(tsv_path, newline="", encoding="utf-8") as f:
            tsv_rows = list(csv.reader(f, delimiter="\t"))
        assert tsv_rows == csv_rows
        assert len(tsv_rows[0]) > 1


def test_unknown_file_format_is_refused(db, tmp_path):
    project = make_project(db, name="bad-format")
    with pytest.raises(KeyError):
        write_tables_csv(
            db, project.id, tmp_path / "out", include_frames=False, file_format="xls"
        )
    assert not (tmp_path / "out").exists()


def test_no_table_query_reads_the_deployment_warnings(db, tmp_path):
    """One entry per unread file, so 1 MB on a large run. Selected beside the
    files it lands in SQLite's sort file once per row: a 931,000-file run
    needed about 950 GB and failed with "database or disk is full"."""
    project = make_project(db, name="csv-warnings")
    dep = make_deployment(
        db, project_id=project.id, warnings=[{"type": "missing_timestamp", "path": "a"}]
    )
    seq = make_sequence_with_files(
        db, deployment_id=dep.id, sequence_start_local=datetime(2024, 6, 15, 9, 0, 0)
    )
    make_detection(db, file_id=seq.files[0].id, confidence=0.9, label="deer")
    db.commit()

    statements: list[str] = []

    def record(conn, cursor, statement, *args):
        statements.append(statement)

    engine = db.get_bind()
    event.listen(engine, "before_cursor_execute", record)
    try:
        write_tables_csv(db, project.id, tmp_path / "out", include_frames=True)
    finally:
        event.remove(engine, "before_cursor_execute", record)

    assert any("deployments.folder_path" in s for s in statements)
    assert not any("deployments.warnings" in s for s in statements)


def test_a_failed_save_keeps_the_earlier_table(tmp_path):
    path = tmp_path / DETECTIONS_FILENAME
    write_csv(path, ["a"], [["good"]], escape_formulas=True)
    before = path.read_bytes()

    def rows():
        yield ["half"]
        raise RuntimeError("database or disk is full")

    with pytest.raises(RuntimeError):
        write_csv(path, ["a"], rows(), escape_formulas=True)

    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("name", ["table.csv", "table.xlsx"])
def test_a_table_open_in_excel_is_named_and_kept(tmp_path, monkeypatch, name):
    """Windows refuses to replace an open file. The user saw "[WinError 5]
    Access is denied" with two paths."""
    path = tmp_path / name
    path.write_bytes(b"earlier")

    def refuse(self, target):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(Path, "replace", refuse)

    with pytest.raises(PermissionError, match=f"^{name} is open in another program"):
        if name.endswith("csv"):
            write_csv(path, ["a"], [["new"]], escape_formulas=True)
        else:
            write_xlsx_multi([("Sheet", ["a"], [["new"]])], path)

    assert path.read_bytes() == b"earlier"
    assert list(tmp_path.iterdir()) == [path]
