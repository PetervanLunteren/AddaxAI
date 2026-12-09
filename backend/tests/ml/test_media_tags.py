"""The metadata tags and the label filter read the boxes the folder reads.

``passing_detections_for_file`` is the one query for "which boxes of this
file count". These tests pin that ``build_tag_set`` and
``file_is_dropped_by_filter`` go through it: a rejected box names no tag
and rescues no excluded file, and a video is tagged once per track, by
its card.
"""

import json

from sqlalchemy.orm import Session

from app.ml.postprocessing_outputs._exif_writer import DetectionTagSet, build_tag_set
from app.ml.postprocessing_outputs._label_filter import (
    file_is_dropped_by_filter,
    passing_detections_for_file,
)
from app.models import File, Project
from tests.conftest import (
    make_deployment,
    make_detection,
    make_file,
    make_project,
    make_track,
)

THRESHOLD = 0.5


def _project_and_file(db: Session, **file_kw) -> tuple[Project, File]:
    project = make_project(db)
    deployment = make_deployment(db, project_id=project.id)
    return project, make_file(db, deployment_id=deployment.id, **file_kw)


def _tags(db: Session, project: Project, file: File) -> DetectionTagSet | None:
    return build_tag_set(
        db,
        file,
        project,
        "0.0.0",
        media_threshold=THRESHOLD,
        detection_model_id="MD",
    )


def _tagged_labels(tags: DetectionTagSet) -> list[str]:
    return [d["label"] for d in json.loads(tags.user_comment_json)["detections"]]


def test_a_rejected_box_names_no_tag(db: Session) -> None:
    project, file = _project_and_file(db)
    make_detection(
        db, file_id=file.id, label="false detection", confidence=0.95, verified=True
    )

    assert _tags(db, project, file) is None


def test_a_box_the_model_called_blank_names_no_tag(db: Session) -> None:
    project, file = _project_and_file(db)
    make_detection(db, file_id=file.id, label="blank", confidence=0.9)

    assert _tags(db, project, file) is None


def test_a_rejected_box_beside_a_real_one_stays_out_of_the_tags(db: Session) -> None:
    project, file = _project_and_file(db)
    make_detection(
        db, file_id=file.id, label="red deer", common_name="Red deer", confidence=0.8
    )
    make_detection(
        db, file_id=file.id, label="false detection", confidence=0.95, verified=True
    )

    tags = _tags(db, project, file)

    assert tags is not None
    assert _tagged_labels(tags) == ["red deer"]
    assert tags.species_tags == ("Red deer",)
    assert tags.image_description == "Red deer 80%"


def test_a_video_is_tagged_once_per_track_by_its_card(db: Session) -> None:
    project, file = _project_and_file(db, file_type="video", file_format="mp4")
    track = make_track(db, file_id=file.id)  # card on frame 60
    for frame, label in ((30, "domestic cat"), (60, "red fox"), (90, "domestic cat")):
        make_detection(
            db,
            file_id=file.id,
            frame_number=frame,
            track_id=track.id,
            label=label,
            common_name=label.capitalize(),
            confidence=0.8,
        )

    tags = _tags(db, project, file)

    assert tags is not None
    assert _tagged_labels(tags) == ["red fox"]
    assert tags.species_tags == ("Red fox",)


def test_the_tags_name_the_boxes_that_decide_the_folder(db: Session) -> None:
    project, file = _project_and_file(db)
    make_detection(db, file_id=file.id, label="red deer", confidence=0.6, verified=True)
    make_detection(db, file_id=file.id, label="roe deer", confidence=0.9)
    make_detection(db, file_id=file.id, label="wild boar", confidence=0.2)

    tags = _tags(db, project, file)

    assert tags is not None
    assert _tagged_labels(tags) == [
        d.label for d in passing_detections_for_file(db, file, THRESHOLD)
    ]
    # Verified first, then confidence; the box under the threshold is out.
    assert _tagged_labels(tags) == ["red deer", "roe deer"]


def test_a_rejected_box_does_not_bring_an_excluded_file_back(db: Session) -> None:
    _, file = _project_and_file(db)
    make_detection(db, file_id=file.id, label="red deer", confidence=0.8)
    excluded = frozenset({"red deer"})
    assert file_is_dropped_by_filter(db, file, THRESHOLD, excluded)

    make_detection(
        db, file_id=file.id, label="false detection", confidence=0.7, verified=True
    )

    assert file_is_dropped_by_filter(db, file, THRESHOLD, excluded)
