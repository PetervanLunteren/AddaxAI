"""
File schemas for API requests and responses.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, field_serializer

from app.utils.datetime_serialization import serialize_local_datetime


class DetectionResponse(BaseModel):
    """Detection response schema.

    bbox fields are nullable because box-less observations (species
    seen in a video clip without a frame-anchored ROI) have no spatial
    annotation. All four fields are null-together for those rows; AI
    and user-drawn detections set all four.

    ``verified`` and ``job_id`` are what the drawing rule needs, and
    both are required rather than defaulted so a source row missing
    either fails loudly here instead of arriving as a plausible value.
    ``verified`` carries the threshold override (a box a human
    confirmed draws at any confidence); ``job_id`` is null exactly for
    a box a person drew, which is the only exact marker of one. The
    frontend has declared both on this payload for a long time while
    this schema dropped them, so the type checker could not see the
    hole: reading either gave ``undefined``, which reads as "not
    verified" and as "not human-drawn".
    """

    id: str
    category: str
    confidence: float
    bbox_x: float | None
    bbox_y: float | None
    bbox_width: float | None
    bbox_height: float | None
    label: str | None
    label_confidence: float | None
    common_name: str | None = None
    scientific_name: str | None = None
    label_taxonomy_id: str | None = None
    classification_method: str | None = None
    frame_number: int | None = None
    verified: bool
    job_id: str | None
    # Required like the two above: a missing value must fail here, not
    # arrive as undefined and read as "untracked".
    track_id: str | None
    # Metres from the camera, the third line of the box label. Null when not
    # estimated, MAX_M (25) for "25 m or more". Required for the same reason.
    distance_m: float | None

    class Config:
        from_attributes = True


class TrackResponse(BaseModel):
    """One animal a tracker followed through a video (models/track.py).

    What the viewers need to place a track in time: the box on
    `representative_frame_number` is the track's card, and the image
    endpoint decodes any frame of the clip with `?frame=`.
    """

    id: str
    track_key: int
    start_frame: int
    end_frame: int
    frame_count: int
    max_confidence: float
    representative_frame_number: int

    class Config:
        from_attributes = True


class FileResponse(BaseModel):
    """File response schema."""

    id: str
    deployment_id: str
    file_path: str
    file_type: str
    file_format: str
    size_bytes: int | None
    width_px: int | None
    height_px: int | None
    captured_at_local: datetime | None
    created_at_utc: datetime
    best_frame_number: int | None = None
    best_frame_path: str | None = None
    frame_rate: float | None = None
    # Clip length, stored at ingest for videos; None for images and for
    # videos analysed before it was stored.
    duration_seconds: float | None = None
    observation_type: str = "unclassified"
    verified: bool = False
    verified_at_utc: datetime | None = None
    notes: str | None = None
    favorited: bool = False
    flagged: bool = False
    flagged_at_utc: datetime | None = None
    source_video_id: str | None = None
    source_frame_number: int | None = None

    # captured_at_local is naive wall-clock time at the camera. Rendered
    # with the offset that applies on the file's local date, read from
    # the active project timezone in the request context. See
    # DEVELOPERS.md "Datetime conventions".
    @field_serializer("captured_at_local")
    def _serialize_captured_at_local(self, value: datetime | None) -> str | None:
        return serialize_local_datetime(value) if value else None  # type: ignore[return-value]

    class Config:
        from_attributes = True


# Which boxes a file comes with. "all" is every box of every frame, what
# a viewer, the player and the timeline need. "cards" is what a tile or a
# bulk action needs: a photo's boxes, and for a clip the cover frame's
# boxes plus one box per track on its representative frame. A BRUV clip
# is 59,000 boxes and 28 MB in "all", about 2,300 and 1 MB in "cards"
# (2026-11-02).
FileScope = Literal["all", "cards"]


class MaxAtOnce(BaseModel):
    """The most boxes of one species in any one frame of the file, at the
    project's counting threshold: the file's MaxN, the rule
    `calculate_max_n_for_sequence` applies per sequence. `frame_number` is the
    first frame that reached it, null for a photo."""

    label_taxonomy_id: str | None
    label: str | None
    category: str
    count: int
    frame_number: int | None


class FileWithDetections(FileResponse):
    """File with detections response schema."""

    detections: list[DetectionResponse]
    # Per species, computed in the database whatever the scope, so a tile
    # chip and a timeline marker read one number.
    max_at_once: list[MaxAtOnce] = []
    # The animals a tracker followed through this video; empty for images
    # and untracked videos.
    tracks: list[TrackResponse] = []
    # The camera (subfolder name) this file came from, for files of a
    # paired-cameras deployment. None otherwise, and for root-level files.
    camera: str | None = None

    class Config:
        from_attributes = True


class FileUpdate(BaseModel):
    """Schema for updating a file (verification, notes, favorited, flagged)."""

    verified: bool | None = None
    notes: str | None = None
    favorited: bool | None = None
    flagged: bool | None = None


