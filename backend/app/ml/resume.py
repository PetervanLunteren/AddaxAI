"""
What an interrupted analysis keeps, and what it is valid for.

Each step that can continue writes a journal in the deployment's
artifacts folder (`app/ml/inference/journal.py`). This module names the
journals and builds the settings each one is valid for, so the worker,
the folder-run lookup and the re-run path agree on them. See "Resuming
an interrupted analysis" in DEVELOPERS.md.

Photo detection still continues from MegaDetector's own checkpoint
(`detection_checkpoint.py`); `detection_done` counts both.
"""

from __future__ import annotations

from pathlib import Path

from app.ml import detection_checkpoint as ckpt
from app.ml.inference import journal

VIDEO_DETECTION_JOURNAL = "detection_video.jsonl"
VIDEO_CLASSIFICATION_JOURNAL = "classification_video.jsonl"
IMAGE_CLASSIFICATION_JOURNAL = "classification_image.jsonl"
JOURNALS = (
    VIDEO_DETECTION_JOURNAL,
    VIDEO_CLASSIFICATION_JOURNAL,
    IMAGE_CLASSIFICATION_JOURNAL,
)

# What Continue keeps of the artifacts folder. `video_frames` holds the
# track crops the video journal's lines were written beside.
KEEP_ON_CONTINUE = frozenset(
    (*ckpt.CHECKPOINT_FILES, *JOURNALS, "video_frames")
)


def video_detection_settings(
    detection_model_id: str,
    image_size: int | None,
    augment: bool,
    fps: float,
) -> dict:
    """What a video's boxes depend on. The tracker's values follow from
    the detector and the app's constants, so the detector id covers them."""
    return {
        "detection_model_id": detection_model_id,
        "image_size": image_size,
        "augment": augment,
        "fps": fps,
    }


def photo_detection_settings(
    detection_model_id: str, image_size: int | None, augment: bool
) -> dict:
    """What a photo's boxes depend on."""
    return {
        "detection_model_id": detection_model_id,
        "image_size": image_size,
        "augment": augment,
    }


def classification_settings(classification_model_id: str, detection: dict) -> dict:
    """What a crop's species depends on: the species model, and the boxes
    it was cut from. Other detection settings make other boxes, so they
    start classification over too."""
    return {"classification_model_id": classification_model_id, "detection": detection}


def detection_done(
    folder: Path,
    photo_meta: ckpt.CheckpointMeta | None,
    video_settings: dict | None,
) -> int:
    """How many files an interrupted run finished detecting under these
    settings: photos from the checkpoint, videos from the journal."""
    photos = ckpt.inspect(folder, photo_meta) if photo_meta else None
    videos = (
        journal.count(folder / VIDEO_DETECTION_JOURNAL, video_settings)
        if video_settings
        else 0
    )
    return (photos.images_done if photos else 0) + videos
