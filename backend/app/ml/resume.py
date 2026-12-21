"""
What an interrupted analysis keeps, and what it is valid for.

Each model step writes a journal in the deployment's artifacts folder
(`app/ml/inference/journal.py`). This module names the journals and
builds the settings each one is valid for, so the worker, the folder-run
lookup and the re-run path agree on them. See "Resuming an interrupted
analysis" in DEVELOPERS.md.
"""

from __future__ import annotations

from pathlib import Path

from app.ml.inference import journal

IMAGE_DETECTION_JOURNAL = "detection_image.jsonl"
VIDEO_DETECTION_JOURNAL = "detection_video.jsonl"
IMAGE_CLASSIFICATION_JOURNAL = "classification_image.jsonl"
VIDEO_CLASSIFICATION_JOURNAL = "classification_video.jsonl"
JOURNALS = (
    IMAGE_DETECTION_JOURNAL,
    VIDEO_DETECTION_JOURNAL,
    IMAGE_CLASSIFICATION_JOURNAL,
    VIDEO_CLASSIFICATION_JOURNAL,
)

# What Continue keeps of the artifacts folder. `video_frames` holds the
# track crops and cover frames the journals' lines were written beside.
KEEP_ON_CONTINUE = frozenset((*JOURNALS, "video_frames"))


def artifacts_dir(deployment_folder: Path, project_id: str) -> Path:
    """The project-scoped artifacts folder of a deployment."""
    return deployment_folder / ".addaxai" / "projects" / project_id


def photo_detection_settings(
    detection_model_id: str, image_size: int | None, augment: bool
) -> dict:
    """What a photo's boxes depend on."""
    return {
        "detection_model_id": detection_model_id,
        "image_size": image_size,
        "augment": augment,
    }


def video_detection_settings(
    detection_model_id: str,
    image_size: int | None,
    augment: bool,
    fps: float,
) -> dict:
    """What a video's boxes depend on. The tracker's values follow from
    the detector and the app's constants, so the detector id covers them."""
    return {**photo_detection_settings(detection_model_id, image_size, augment), "fps": fps}


def classification_settings(classification_model_id: str, detection: dict) -> dict:
    """What a crop's species depends on: the species model, and the boxes
    it was cut from. Other detection settings make other boxes, so they
    start classification over too."""
    return {"classification_model_id": classification_model_id, "detection": detection}


def files_done(
    folder: Path,
    photo_settings: dict | None,
    video_settings: dict | None,
    classification_model_id: str | None,
    *,
    detects: bool,
) -> int:
    """How many files an interrupted run finished in its first model step
    under these settings, photos and videos together. None skips that
    kind.

    The first step is detection, and classification for a run that does
    not detect (a full-image species model), whose journals hold one line
    per file too. It is the step whose work would be lost first, so its
    count is what the re-run dialog and the failure message go by.
    """
    names = (
        (IMAGE_DETECTION_JOURNAL, VIDEO_DETECTION_JOURNAL)
        if detects
        else (IMAGE_CLASSIFICATION_JOURNAL, VIDEO_CLASSIFICATION_JOURNAL)
    )
    done = 0
    for name, detection in zip(names, (photo_settings, video_settings), strict=True):
        if detection is None:
            continue
        settings = (
            detection
            if detects
            else classification_settings(classification_model_id, detection)
        )
        done += journal.count(folder / name, settings)
    return done
