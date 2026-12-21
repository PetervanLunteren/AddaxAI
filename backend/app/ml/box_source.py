"""Where the boxes for a species model come from.

Every classification model answers one question in the catalog
(``ModelManifest.boxes_from``): a detector finds the animals, the whole
image is the box, or the model finds the animals itself. This module is
the only reader of that answer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.ml.manifest_manager import ManifestManager
from app.ml.schemas.model_manifest import ModelManifest

if TYPE_CHECKING:
    from app.models import Project

DETECTOR = "detector"
FULL_IMAGE = "full_image"
SELF = "self"

BOX_SOURCES = (DETECTOR, FULL_IMAGE, SELF)


def box_source_of(manifest: ModelManifest) -> str:
    """The box source of a species model. A value this app does not know
    is a catalog error, reported by name rather than run as a crop
    classifier."""
    if manifest.boxes_from not in BOX_SOURCES:
        raise ValueError(
            f"model {manifest.model_id} declares boxes_from {manifest.boxes_from!r} in "
            f"the catalog; expected one of {list(BOX_SOURCES)}"
        )
    return manifest.boxes_from


def _project_box_source(project: Project, manifest_manager: ManifestManager | None) -> str:
    """The box source of a project's species model, DETECTOR without one.

    A species model that is not installed cannot say where its boxes come
    from; the project's detector is the answer then, so a display or a
    readiness check never fails on a missing model.
    """
    if not project.classification_model_id:
        return DETECTOR
    manager = manifest_manager or ManifestManager()
    try:
        classifier = manager.get_model(project.classification_model_id)
    except ValueError:
        return DETECTOR
    return box_source_of(classifier)


def uses_detector(project: Project, manifest_manager: ManifestManager | None = None) -> bool:
    """Does an analysis of this project run its stored detector?

    False for a full-image model and for one that detects by itself. A
    project keeps a detector id either way (the column is never empty),
    so this is what says whether that model has to be installed.
    """
    return _project_box_source(project, manifest_manager) == DETECTOR


def detects_boxes(project: Project, manifest_manager: ManifestManager | None = None) -> bool:
    """Does an analysis of this project run a detection step at all? False
    only for a full-image model, whose box is the whole image."""
    return _project_box_source(project, manifest_manager) != FULL_IMAGE


def box_model_id(project: Project, manifest_manager: ManifestManager | None = None) -> str:
    """The id of the model that makes this project's boxes.

    The species model when it detects by itself, else the project's
    detector: what a results file, a journal and an export name as
    the detection model.
    """
    if _project_box_source(project, manifest_manager) == SELF:
        return project.classification_model_id
    return project.detection_model_id
