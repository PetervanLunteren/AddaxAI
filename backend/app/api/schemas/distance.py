"""
Schemas for the reference of distance estimation.

A deployment's reference is one picture of the empty scene (the reference
frame) and points at a known distance, each on that picture or on another
picture of the same camera, with the fit report a Check produced for
exactly those points. It is stored whole on
``Deployment.distance_reference``. The method is in
``app/ml/inference/distance.py``.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.ml.inference.distance import MAX_M, MIN_M

# The fewest points a reference may have. Two fix a line, the third is
# what makes the leave-one-out error, the only honest figure for a
# reference, possible at all.
MIN_POINTS = 3

class DistancePicture(BaseModel):
    """A photo (``frame`` None) or one frame of a video."""

    file_id: str
    frame: int | None = Field(default=None, ge=0)


class DistancePoint(DistancePicture):
    """A spot at a known distance, as fractions of the picture, origin top left."""

    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    distance_m: float = Field(ge=MIN_M, le=MAX_M)


class DistanceReferenceInput(BaseModel):
    """What the user sets: the reference frame and the points."""

    reference: DistancePicture
    points: list[DistancePoint] = Field(min_length=MIN_POINTS)


class DistancePointFit(BaseModel):
    """One point as the fit sees it, in the order of the points."""

    fitted_m: float
    # Fitted minus known when the other points have to predict this one.
    left_out_error_m: float


class DistanceFit(BaseModel):
    """The fit report of a Check."""

    slope: float
    intercept: float
    points: list[DistancePointFit]
    # The mean size of the left-out errors: the figure the dialog shows.
    expected_error_m: float


class DistanceReference(DistanceReferenceInput):
    """A saved reference: the points with the fit a Check gave for them."""

    fit: DistanceFit

    @model_validator(mode="after")
    def _one_fit_per_point(self) -> "DistanceReference":
        if len(self.fit.points) != len(self.points):
            raise ValueError("the fit does not belong to these points: check them again")
        return self


class DistanceLineLabel(BaseModel):
    """Where to write the distance of a line drawn over the reference
    frame: a point on the line, as fractions of the picture."""

    distance_m: float
    x: float
    y: float


class DistanceCheckResponse(BaseModel):
    """The fit report of a Check, with two pictures of the reference frame
    as PNG data URLs on the depth model's grid, to stretch over the photo:
    the model's depth as colours, which has no metres, and the distance
    lines from the points, with where to label them."""

    fit: DistanceFit
    line_labels: list[DistanceLineLabel]
    depth_picture: str
    lines_picture: str


class DistanceReferenceState(BaseModel):
    """What the reference dialog opens with."""

    reference: DistanceReference | None
    # The reference frame the app proposes. None for a deployment without
    # files.
    proposed: DistancePicture | None
    # A paired deployment is two cameras, which one reference cannot hold.
    paired_cameras: bool


class DistanceFileItem(BaseModel):
    """One photo or video of the deployment, in time order."""

    id: str
    file_type: Literal["image", "video"]
    captured_at_local: datetime | None
    # Nothing on it, as the analysis sees it: what a reference frame
    # should be.
    empty: bool
    # Taken in the hours the app proposes a reference frame from: broad
    # daylight by the clock, since there are no sun times to go by.
    midday: bool
