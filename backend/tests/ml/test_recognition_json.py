"""Tests for the recognition_json postprocess output module.

Pins the canonical AddaxAI / Timelapse recognition JSON shape so a
folder run's output stays interchangeable with what the Timelapse
Analyser and existing downstream tooling expect.
"""

import json
import uuid
from pathlib import Path

import pytest

from app.ml.postprocessing_outputs import recognition_json
from app.ml.postprocessing_outputs.recognition_json import (
    RECOGNITION_JSON_FILENAME,
    write_recognition_json,
)
from app.models import Deployment, LabelTaxonomy
from tests.conftest import (
    make_deployment,
    make_detection,
    make_file,
    make_project,
)


def _make_taxonomy(db, **kw) -> LabelTaxonomy:
    defaults = dict(
        id=str(uuid.uuid4()),
        classification_model_id="TEST-MODEL",
        name="fox",
        scientific_name="Vulpes vulpes",
        level="species",
    )
    defaults.update(kw)
    tax = LabelTaxonomy(**defaults)
    db.add(tax)
    db.flush()
    return tax


def _load_json(target_dir: Path) -> dict:
    """Read the recognition file from a finished run."""
    path = target_dir / RECOGNITION_JSON_FILENAME
    assert path.is_file(), f"recognition file missing at {path}"
    with open(path) as f:
        return json.load(f)


def test_output_has_canonical_top_level_keys(db, tmp_path):
    project = make_project(db, name="rj-keys")
    dep = make_deployment(
        db,
        project_id=project.id,
        folder_path=str(tmp_path / "src"),
    )
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "IMG_001.jpg"),
        observation_type="animal",
    )
    make_detection(
        db,
        file_id=file.id,
        category="animal",
        confidence=0.9,
        bbox_x=0.1,
        bbox_y=0.1,
        bbox_width=0.3,
        bbox_height=0.3,
    )

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)

    payload = _load_json(target)
    assert set(payload.keys()) >= {
        "images",
        "detection_categories",
        "classification_categories",
        "info",
    }
    # MD category mapping matches the rest of the codebase.
    assert payload["detection_categories"] == {
        "1": "animal",
        "2": "person",
        "3": "vehicle",
    }
    # info.addaxai is the canonical metadata block.
    assert "addaxai" in payload["info"]
    info = payload["info"]["addaxai"]
    assert info["detection_model"] == project.detection_model_id
    assert "classification_completion_time" in info


def test_info_block_carries_reproducibility_settings(db, tmp_path):
    """info.addaxai records the app version and the result-affecting run
    settings, so the run is reproducible from the JSON alone."""
    project = make_project(
        db,
        name="rj-repro",
        mode="folder_run",
        taxonomic_rollup=True,
        country_code="NLD",
    )
    dep = make_deployment(db, project_id=project.id, folder_path=str(tmp_path / "src"))

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    payload = _load_json(target)

    addaxai = payload["info"]["addaxai"]
    from app import __version__ as APP_VERSION

    assert addaxai["version"] == APP_VERSION
    assert addaxai["export_source"] == "folder-run"
    # deployment_id and the trimmed settings are intentionally absent.
    assert "deployment_id" not in addaxai
    settings = addaxai["settings"]
    # No detection threshold: the file is the complete record, nothing
    # in it is threshold-filtered (Dan's must-fix).
    assert "counting_threshold" not in settings
    assert settings["taxonomic_rollup"] is True
    assert settings["country_code"] == "NLD"
    assert "taxonomic_rollup_threshold" not in settings
    assert "timezone" not in settings
    assert "excluded_classes" not in settings


def test_detection_serialisation_matches_canonical_shape(db, tmp_path):
    project = make_project(db, name="rj-shape")
    dep = make_deployment(
        db,
        project_id=project.id,
        folder_path=str(tmp_path / "src"),
    )
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "IMG_001.jpg"),
        observation_type="animal",
    )
    make_detection(
        db,
        file_id=file.id,
        category="animal",
        confidence=0.873,
        label="dog",
        label_confidence=0.91,
        bbox_x=0.10,
        bbox_y=0.20,
        bbox_width=0.30,
        bbox_height=0.40,
    )

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    payload = _load_json(target)

    assert len(payload["images"]) == 1
    img = payload["images"][0]
    assert img["file"] == "IMG_001.jpg"  # path relative to deployment folder
    assert len(img["detections"]) == 1
    det = img["detections"][0]

    # Category serialised as the MD numeric id string.
    assert det["category"] == "1"
    assert det["conf"] == pytest.approx(0.873)
    assert det["bbox"] == [
        pytest.approx(0.10),
        pytest.approx(0.20),
        pytest.approx(0.30),
        pytest.approx(0.40),
    ]
    # Classifications are a list of [id_str, confidence] pairs.
    assert det["classifications"] == [["1", pytest.approx(0.91)]]


def test_video_detections_are_emitted_in_frame_order(db, tmp_path):
    """A video's detections come out ordered by frame_number, so the JSON
    reads sequentially rather than in the confidence order used for images."""
    project = make_project(db, name="rj-frame-order")
    dep = make_deployment(
        db, project_id=project.id, folder_path=str(tmp_path / "src")
    )
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "clip.avi"),
        file_type="video",
        observation_type="animal",
    )
    # Insert out of frame order, with confidences that would scatter the
    # frames if sorted by confidence (frame 36 is most confident, 180 least).
    for frame, conf in [(180, 0.80), (36, 0.99), (60, 0.90)]:
        make_detection(
            db,
            file_id=file.id,
            category="animal",
            confidence=conf,
            frame_number=frame,
            bbox_x=0.1,
            bbox_y=0.1,
            bbox_width=0.2,
            bbox_height=0.2,
        )

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    payload = _load_json(target)

    dets = payload["images"][0]["detections"]
    assert [d["frame_number"] for d in dets] == [36, 60, 180]


def test_classification_categories_map_built_from_labels(db, tmp_path):
    project = make_project(db, name="rj-classes")
    dep = make_deployment(
        db,
        project_id=project.id,
        folder_path=str(tmp_path / "src"),
    )
    file_a = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "a.jpg"),
        observation_type="animal",
    )
    file_b = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "b.jpg"),
        observation_type="animal",
    )
    make_detection(
        db,
        file_id=file_a.id,
        category="animal",
        confidence=0.9,
        label="dog",
        label_confidence=0.8,
        bbox_x=0.1,
        bbox_y=0.1,
        bbox_width=0.3,
        bbox_height=0.3,
    )
    make_detection(
        db,
        file_id=file_b.id,
        category="animal",
        confidence=0.9,
        label="cat",
        label_confidence=0.7,
        bbox_x=0.1,
        bbox_y=0.1,
        bbox_width=0.3,
        bbox_height=0.3,
    )

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    payload = _load_json(target)

    # Both labels show up with monotonic string ids.
    classes = payload["classification_categories"]
    assert set(classes.values()) == {"dog", "cat"}
    assert set(classes.keys()) == {"1", "2"}


def test_classification_category_descriptions_carry_taxonomy(db, tmp_path):
    """The 7-token taxonomy strings are rebuilt from label_taxonomy, keyed
    by the same classification category id, matching results mode."""
    project = make_project(db, name="rj-tax")
    dep = make_deployment(
        db, project_id=project.id, folder_path=str(tmp_path / "src"),
    )
    tax = _make_taxonomy(
        db,
        name="fox",
        taxon_class="Mammalia",
        taxon_order="Carnivora",
        taxon_family="Canidae",
        taxon_genus="Vulpes",
        taxon_species="vulpes",
    )
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "IMG.jpg"),
        observation_type="animal",
    )
    make_detection(
        db,
        file_id=file.id,
        category="animal",
        confidence=0.9,
        label="fox",
        label_confidence=0.8,
        label_taxonomy_id=tax.id,
        bbox_x=0.1, bbox_y=0.1, bbox_width=0.3, bbox_height=0.3,
    )

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    payload = _load_json(target)

    classes = payload["classification_categories"]
    fox_id = next(cid for cid, name in classes.items() if name == "fox")
    descriptions = payload["classification_category_descriptions"]
    # 7-token, all lowercase: name;class;order;family;genus;species;name
    assert descriptions[fox_id] == (
        "fox;mammalia;carnivora;canidae;vulpes;vulpes;fox"
    )


def test_custom_label_without_ranks_has_no_description(db, tmp_path):
    """A label whose taxonomy carries no ranks (a user-invented label) gets
    no description entry, and the key is omitted when nothing has taxonomy."""
    project = make_project(db, name="rj-custom")
    dep = make_deployment(
        db, project_id=project.id, folder_path=str(tmp_path / "src"),
    )
    tax = _make_taxonomy(db, name="fake-bird", level="unknown", is_custom=True)
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "IMG.jpg"),
        observation_type="animal",
    )
    make_detection(
        db,
        file_id=file.id,
        category="animal",
        confidence=0.9,
        label="fake-bird",
        label_confidence=1.0,
        label_taxonomy_id=tax.id,
        bbox_x=0.1, bbox_y=0.1, bbox_width=0.3, bbox_height=0.3,
    )

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    payload = _load_json(target)

    assert "fake-bird" in payload["classification_categories"].values()
    assert "classification_category_descriptions" not in payload


def test_image_carries_exif_and_dimensions(db, tmp_path):
    """Per-image exif_metadata (DateTimeOriginal + GPSInfo) and width/height
    are restored from the File row, matching what MegaDetector writes and
    merge_json_files passes through."""
    project = make_project(db, name="rj-exif")
    dep = make_deployment(
        db, project_id=project.id, folder_path=str(tmp_path / "src"),
    )
    exif = {
        "DateTimeOriginal": "2024:06:15 08:30:00",
        "GPSInfo": {"GPSLatitude": 52.1, "GPSLongitude": 5.2},
    }
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "IMG.jpg"),
        observation_type="animal",
        width_px=4000,
        height_px=3000,
        exif_data=exif,
    )
    make_detection(
        db, file_id=file.id, category="animal", confidence=0.9,
        bbox_x=0.1, bbox_y=0.1, bbox_width=0.3, bbox_height=0.3,
    )

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    payload = _load_json(target)

    img = payload["images"][0]
    assert img["width"] == 4000
    assert img["height"] == 3000
    assert img["exif_metadata"] == exif


def test_image_without_exif_omits_the_keys(db, tmp_path):
    """When the File has no EXIF / dimensions, the optional keys are absent
    rather than emitted as null."""
    project = make_project(db, name="rj-no-exif")
    dep = make_deployment(
        db, project_id=project.id, folder_path=str(tmp_path / "src"),
    )
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "IMG.jpg"),
        observation_type="animal",
    )
    make_detection(
        db, file_id=file.id, category="animal", confidence=0.9,
        bbox_x=0.1, bbox_y=0.1, bbox_width=0.3, bbox_height=0.3,
    )

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    payload = _load_json(target)

    img = payload["images"][0]
    assert "exif_metadata" not in img
    assert "width" not in img
    assert "height" not in img


def test_detection_without_label_omits_classifications(db, tmp_path):
    project = make_project(db, name="rj-no-cls")
    dep = make_deployment(
        db,
        project_id=project.id,
        folder_path=str(tmp_path / "src"),
    )
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "IMG.jpg"),
        observation_type="animal",
    )
    make_detection(
        db,
        file_id=file.id,
        category="animal",
        confidence=0.9,
        label=None,
        bbox_x=0.1,
        bbox_y=0.1,
        bbox_width=0.3,
        bbox_height=0.3,
    )

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    payload = _load_json(target)

    det = payload["images"][0]["detections"][0]
    assert "classifications" not in det


def test_a_box_the_model_rejected_is_in_the_file(db, tmp_path):
    """The file is the complete record of the run, so a box the
    classifier called "false detection" is written with that
    classification, the same way SpeciesNet's own output carries
    "blank". Timelapse and downstream scripts see the box and the
    model's verdict on it, and can decide for themselves."""
    project = make_project(db, name="rj-rejected")
    dep = make_deployment(
        db, project_id=project.id, folder_path=str(tmp_path / "src"),
    )
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "IMG.jpg"),
        observation_type="blank",
    )
    make_detection(
        db, file_id=file.id, category="animal", confidence=0.83,
        label="false detection", label_confidence=0.954, verified=False,
        bbox_x=0.15, bbox_y=0.54, bbox_width=0.1, bbox_height=0.07,
    )

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    payload = _load_json(target)

    (det,) = payload["images"][0]["detections"]
    assert det["conf"] == 0.83
    assert det["verified"] is False
    (class_id, score) = det["classifications"][0]
    assert score == 0.954
    assert payload["classification_categories"][class_id] == "false detection"


def test_verified_flag_per_detection(db, tmp_path):
    """Each detection carries its human-verified state, so the folder JSON
    captures review status from the DB (not present in raw results-mode
    output, but a deliberate addaxai extension)."""
    project = make_project(db, name="rj-verified")
    dep = make_deployment(
        db, project_id=project.id, folder_path=str(tmp_path / "src"),
    )
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "IMG.jpg"),
        observation_type="animal",
    )
    make_detection(
        db, file_id=file.id, category="animal", confidence=0.95,
        verified=True, bbox_x=0.1, bbox_y=0.1, bbox_width=0.2, bbox_height=0.2,
    )
    make_detection(
        db, file_id=file.id, category="animal", confidence=0.90,
        verified=False, bbox_x=0.5, bbox_y=0.5, bbox_width=0.2, bbox_height=0.2,
    )

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    payload = _load_json(target)

    dets = payload["images"][0]["detections"]
    # Ordered by confidence desc: the 0.95 (verified) detection comes first.
    assert [d["verified"] for d in dets] == [True, False]


def test_video_frame_number_preserved(db, tmp_path):
    project = make_project(db, name="rj-video")
    dep = make_deployment(
        db,
        project_id=project.id,
        folder_path=str(tmp_path / "src"),
    )
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "VID.mp4"),
        file_type="video",
        file_format="mp4",
        observation_type="animal",
    )
    make_detection(
        db,
        file_id=file.id,
        category="animal",
        confidence=0.9,
        bbox_x=0.1,
        bbox_y=0.1,
        bbox_width=0.3,
        bbox_height=0.3,
        frame_number=42,
    )

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    payload = _load_json(target)

    det = payload["images"][0]["detections"][0]
    assert det["frame_number"] == 42


def test_video_frame_rate_and_frames_processed_emitted(db, tmp_path):
    """MD output format 1.6 requires frame_rate + frames_processed on
    every video entry; Timelapse fails to import videos without
    frame_rate (beta feedback from Saul). Image entries carry neither."""
    project = make_project(db, name="rj-video-fields")
    dep = make_deployment(
        db,
        project_id=project.id,
        folder_path=str(tmp_path / "src"),
    )
    make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "VID.mp4"),
        file_type="video",
        file_format="mp4",
        observation_type="animal",
        frame_rate=20.0,
        frames_processed=[0, 20, 40],
    )
    make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "IMG.jpg"),
        observation_type="animal",
    )

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    payload = _load_json(target)

    entries = {e["file"]: e for e in payload["images"]}
    video = entries["VID.mp4"]
    assert video["frame_rate"] == 20.0
    assert video["frames_processed"] == [0, 20, 40]
    image = entries["IMG.jpg"]
    assert "frame_rate" not in image
    assert "frames_processed" not in image
    # The file declares the format version whose video requirements the
    # fields above satisfy.
    assert payload["info"]["format_version"] == "1.6"


def test_legacy_video_without_frames_processed_omits_field(db, tmp_path):
    """Videos ingested before the frames_processed column existed have
    NULL there; the field is omitted rather than emitted as null.
    frame_rate alone is what Timelapse needs."""
    project = make_project(db, name="rj-video-legacy")
    dep = make_deployment(
        db,
        project_id=project.id,
        folder_path=str(tmp_path / "src"),
    )
    make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "OLD.mp4"),
        file_type="video",
        file_format="mp4",
        observation_type="animal",
        frame_rate=20.0,
    )

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    payload = _load_json(target)

    entry = payload["images"][0]
    assert entry["frame_rate"] == 20.0
    assert "frames_processed" not in entry


def test_sequence_level_observation_dropped(db, tmp_path):
    """A detection with no bbox cannot be serialised in the canonical
    shape (there's no place for it in the schema), so it is dropped."""
    project = make_project(db, name="rj-sequence")
    dep = make_deployment(
        db,
        project_id=project.id,
        folder_path=str(tmp_path / "src"),
    )
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "IMG.jpg"),
        observation_type="animal",
    )
    make_detection(
        db,
        file_id=file.id,
        category="animal",
        confidence=0.9,
        bbox_x=None,
        bbox_y=None,
        bbox_width=None,
        bbox_height=None,
    )

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    payload = _load_json(target)

    assert len(payload["images"]) == 1
    assert payload["images"][0]["detections"] == []


def test_filename_is_canonical(db, tmp_path):
    project = make_project(db, name="rj-filename")
    dep = make_deployment(db, project_id=project.id, folder_path=str(tmp_path / "src"))

    target = tmp_path / "out"
    result = write_recognition_json(db, project.id, target, deployment_id=dep.id)

    # One canonical filename, so existing downstream scripts (and the
    # Timelapse Analyser) find it.
    assert result.output_path.endswith("addaxai-recognitions.json")
    assert (target / "addaxai-recognitions.json").is_file()


def test_unknown_project_raises(db, tmp_path):
    with pytest.raises(ValueError, match="not found"):
        write_recognition_json(
            db, "no-such-id", tmp_path / "out", deployment_id="none"
        )


def test_unreadable_files_are_emitted_as_failure_entries(db, tmp_path):
    """MegaDetector's format carries an unreadable file as
    `{"file": ..., "failure": ...}`, and the internal results.json does.
    Without re-emitting them, this file lists fewer videos than the folder
    holds and a downstream tool cannot tell "nothing was found here" apart
    from "this was never looked at"."""
    project = make_project(db, name="rj-failure")
    dep = make_deployment(
        db, project_id=project.id, folder_path=str(tmp_path / "src")
    )
    good = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "IMG_001.jpg"),
    )
    make_detection(db, file_id=good.id, category="animal", confidence=0.9)
    dep.warnings = [
        {
            "type": "video_processing_failure",
            "path": "corrupt-video/broken.mp4",
            "reason": "Error: found no frames in file",
        },
        # Read fine, just undated: it has a real File row and must not be
        # duplicated here as a failure.
        {"type": "missing_timestamp", "path": "/abs/undated.mp4"},
    ]
    db.commit()

    write_recognition_json(db, project.id, tmp_path / "out", deployment_id=dep.id)
    data = _load_json(tmp_path / "out")

    by_file = {i["file"]: i for i in data["images"]}
    assert "corrupt-video/broken.mp4" in by_file
    failure = by_file["corrupt-video/broken.mp4"]
    assert "found no frames" in failure["failure"]
    assert "detections" not in failure
    # The readable file is unaffected and still carries its detections.
    assert by_file["IMG_001.jpg"]["detections"]
    assert not any("undated" in name for name in by_file)


def test_no_failure_entries_when_everything_was_readable(db, tmp_path):
    project = make_project(db, name="rj-clean")
    dep = make_deployment(
        db, project_id=project.id, folder_path=str(tmp_path / "src")
    )
    make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "src" / "IMG_001.jpg"),
    )
    db.commit()

    write_recognition_json(db, project.id, tmp_path / "out", deployment_id=dep.id)
    data = _load_json(tmp_path / "out")

    assert all("failure" not in i for i in data["images"])


def test_video_track_id_round_trips(db, tmp_path):
    """Every box of a tracked clip carries the tracker's own number, so
    the file reads as the run's results.json and re-ingests to the same
    tracks; an untracked box carries none."""
    from tests.conftest import make_track

    project = make_project(db, name="rj-track")
    dep = make_deployment(db, project_id=project.id, folder_path=str(tmp_path / "src"))
    file = make_file(
        db, deployment_id=dep.id, file_path=str(tmp_path / "src" / "VID.mp4"),
        file_type="video", file_format="mp4", observation_type="animal",
    )
    track = make_track(db, file_id=file.id, track_key=4, start_frame=0, end_frame=30,
                       representative_frame_number=0)
    for frame in (0, 30):
        make_detection(db, file_id=file.id, category="animal", confidence=0.9,
                       bbox_x=0.1, bbox_y=0.1, bbox_width=0.3, bbox_height=0.3,
                       frame_number=frame, track_id=track.id)
    make_detection(db, file_id=file.id, category="animal", confidence=0.5,
                   bbox_x=0.5, bbox_y=0.5, bbox_width=0.1, bbox_height=0.1, frame_number=60)

    target = tmp_path / "out"
    write_recognition_json(db, project.id, target, deployment_id=dep.id)
    dets = _load_json(target)["images"][0]["detections"]
    assert [(d["frame_number"], d.get("track_id")) for d in dets] == [(0, 4), (30, 4), (60, None)]


def test_a_detector_category_we_did_not_hardcode_is_still_written(db, tmp_path):
    """The category ids used to be a fixed three, so every box of a
    SharkTrack run had an unknown category and was dropped: a marine
    recognition file held its videos with empty detection lists, which is
    the one export DEVELOPERS.md calls the complete record.
    """
    project = make_project(db)
    dep = make_deployment(db, project_id=project.id)
    f = make_file(db, deployment_id=dep.id, file_path="/fake/drop.mp4")
    make_detection(db, file_id=f.id, category="elasmobranch", confidence=0.9)
    make_detection(db, file_id=f.id, category="elasmobranch", confidence=0.4)
    db.commit()

    write_recognition_json(db, project.id, tmp_path, deployment_id=dep.id)
    data = json.loads((tmp_path / RECOGNITION_JSON_FILENAME).read_text())

    written = [d for img in data["images"] for d in (img.get("detections") or [])]
    assert len(written) == 2
    # MegaDetector's three keep their canonical ids so an existing file
    # reads the same; anything else takes the next free number.
    assert data["detection_categories"] == {
        "1": "animal",
        "2": "person",
        "3": "vehicle",
        "4": "elasmobranch",
    }
    assert {d["category"] for d in written} == {"4"}


def test_a_megadetector_run_keeps_the_map_it_always_had(db, tmp_path):
    """Nothing changes for a camera trap project."""
    project = make_project(db)
    dep = make_deployment(db, project_id=project.id)
    f = make_file(db, deployment_id=dep.id, file_path="/fake/img.jpg")
    make_detection(db, file_id=f.id, category="animal", confidence=0.9)
    make_detection(db, file_id=f.id, category="person", confidence=0.8)
    db.commit()

    write_recognition_json(db, project.id, tmp_path, deployment_id=dep.id)
    data = json.loads((tmp_path / RECOGNITION_JSON_FILENAME).read_text())

    assert data["detection_categories"] == {
        "1": "animal",
        "2": "person",
        "3": "vehicle",
    }
    written = {
        d["category"] for img in data["images"] for d in (img.get("detections") or [])
    }
    assert written == {"1", "2"}


def test_same_second_images_follow_file_names_and_undated_last(db, tmp_path):
    from tests.api.test_export import _burst_with_an_undated_photo

    folder = tmp_path / "cam"
    project = _burst_with_an_undated_photo(db, str(folder))
    dep = db.query(Deployment).filter(Deployment.project_id == project.id).one()

    write_recognition_json(db, project.id, tmp_path / "out", deployment_id=dep.id)

    assert [i["file"] for i in _load_json(tmp_path / "out")["images"]] == [
        "RCNX0001.JPG", "RCNX0002.JPG", "RCNX0003.JPG", "RCNX0000.JPG",
    ]


def test_one_file_per_deployment_relative_to_its_own_folder(db, tmp_path):
    """A project writes one recognition file per deployment: each names
    only its own files, relative to its own folder, and carries only its
    own unreadable-file entries. The folder-run path is the same call
    with the run's single deployment."""
    project = make_project(db, name="rj-two")
    deps = {}
    for name in ("north", "south"):
        folder = tmp_path / name
        deps[name] = make_deployment(
            db,
            project_id=project.id,
            folder_path=str(folder),
            warnings=[
                {
                    "type": "video_processing_failure",
                    "path": str(folder / f"{name}-broken.avi"),
                    "reason": "decode",
                }
            ],
        )
        make_file(
            db,
            deployment_id=deps[name].id,
            file_path=str(folder / "100RECNX" / f"{name}.jpg"),
        )
    db.commit()

    write_recognition_json(
        db, project.id, tmp_path / "north", deployment_id=deps["north"].id
    )
    payload = _load_json(tmp_path / "north")

    assert [i["file"] for i in payload["images"]] == [
        str(Path("100RECNX") / "north.jpg"),
        "north-broken.avi",
    ]
    assert payload["info"]["addaxai"]["export_source"] == "project"


def test_a_deployment_of_another_project_is_refused(db, tmp_path):
    mine = make_project(db, name="rj-mine")
    other = make_project(db, name="rj-other")
    dep = make_deployment(db, project_id=other.id, folder_path=str(tmp_path))
    db.commit()

    with pytest.raises(ValueError, match="not found in project"):
        write_recognition_json(db, mine.id, tmp_path / "out", deployment_id=dep.id)


@pytest.mark.parametrize("n_files", [0, 1, 5])
def test_the_file_reads_as_one_json_dump(db, tmp_path, monkeypatch, n_files):
    """Written image by image and read in batches, it must stay the text
    `json.dump` gives, with every box on its own file."""
    monkeypatch.setattr(recognition_json, "SQL_VAR_CHUNK", 2)
    project = make_project(db, name="json-stream")
    dep = make_deployment(db, project_id=project.id)
    for i in range(n_files):
        file = make_file(db, deployment_id=dep.id, file_path=f"/d/{i}.jpg")
        for _ in range(i):
            make_detection(db, file_id=file.id, label='"quoted"\nünïcode')
    db.commit()

    result = write_recognition_json(db, project.id, tmp_path, deployment_id=dep.id)

    text = Path(result.output_path).read_text()
    data = json.loads(text)
    assert sorted(len(i["detections"]) for i in data["images"]) == list(range(n_files))
    assert result.image_count == n_files
    if n_files:
        assert text == json.dumps(data, indent=2)
