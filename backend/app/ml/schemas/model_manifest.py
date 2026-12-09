"""
Model manifest schema for ML models.

Following DEVELOPERS.md principles:
- Type hints everywhere
- Clear documentation

Based on proven patterns from streamlit-AddaxAI.
"""

from typing import Literal

from pydantic import BaseModel, model_validator

# Region the cls model is trained for. Drives how the classification
# dropdown groups its options. None for detection / embedding models
# (region-agnostic) and as a fallback for legacy cls manifests.
ModelRegion = Literal[
    "global", "africa", "americas", "asia", "europe", "oceania"
]

# Every model category and the folder under models_dir (and the key in
# models.json) that holds it. The one list of categories: the loader, the
# storage paths and the catalog sync all read it, so a new category is
# one line here.
CATEGORY_DIRS: dict[str, str] = {
    "detection": "det",
    "classification": "cls",
    "embedding": "emb",
    # The depth model of distance estimation. One fixed model with no
    # picker: no list route serves this category.
    "depth": "dep",
}


def category_dir(category: str | None) -> str:
    """The models_dir folder of a manifest's `model_category`."""
    if category not in CATEGORY_DIRS:
        raise ValueError(f"Unknown model category: {category!r}")
    return CATEGORY_DIRS[category]


# HuggingFace org that hosts the model repos. A manifest may override the
# repo with an explicit `hf_repo`; everything else follows the convention
# `<DEFAULT_HF_ORG>/<model_id>`.
DEFAULT_HF_ORG = "Addax-Data-Science"


def resolve_hf_repo(model_id: str, hf_repo: str | None = None) -> str:
    """
    Return the HuggingFace repo id for a model.

    Always go through this helper rather than rebuilding the convention
    at the call site. Forgetting the `hf_repo or ...` half is exactly how
    the catalog's taxonomy download ended up pinned to the default org
    and silently 404'ing for the one model that overrides it.
    """
    return hf_repo or f"{DEFAULT_HF_ORG}/{model_id}"


class ExampleImage(BaseModel):
    """One sample training image: where it is and who to credit."""

    url: str
    credit: str


class ModelManifest(BaseModel):
    """
    Model manifest defining all metadata and configuration for an ML model.

    This schema is used to define both detection and classification models.
    Manifests are stored in JSON format and loaded at runtime.
    """

    # Identity
    model_id: str
    friendly_name: str
    # Optional decorative/regional icon. Classification models carry a
    # regional flag; detection / embedding models omit it.
    emoji: str | None = None
    type: str | None = (
        None  # Unused legacy field, kept for backward compatibility with existing manifests
    )
    model_category: str | None = (
        None  # a key of CATEGORY_DIRS, set during loading
    )

    # Environment & Model Files
    env: str
    model_fname: str
    hf_repo: str | None = None
    # A local manifest.json holds nothing beyond its catalog entry. Whether
    # an install still matches upstream is answered by comparing the files
    # themselves (model_storage.find_stale_files), so there is no recorded
    # state here to fall out of date or to be overwritten by write_manifest.

    # Metadata
    description: str
    description_short: str | None = None
    developer: str
    owner: str | None = None
    citation: str | None = None
    license: str | None = None
    info_url: str
    min_app_version: str

    # Classification-specific
    species_list: list[str] | None = None
    # Region the model is trained for. Used to group cls models in the
    # UI dropdown. None for detection / embedding (region-agnostic).
    region: ModelRegion | None = None
    # `boxes_from`: **where the boxes for this species model come from.**
    # One of three values, read through `box_source_of`
    # (app/ml/box_source.py):
    #
    # - "detector": the project's detector finds the animals and this
    #   model names the species in each crop. The default, and every
    #   crop classifier.
    # - "full_image": the model labels the whole frame. No detector runs;
    #   one box covering the image is synthesised for it. See
    #   app.ml.full_image_detection.
    # - "self": the model finds the animals and names the species in one
    #   step. Its own weights run through the detection runtime, with its
    #   `class_mapping`, and no crop classifier runs after it. See
    #   app.ml.species_detections.
    #
    # A plain string for the same reason as `domain`: a value this schema
    # rejected would make ManifestManager skip the whole model silently;
    # `box_source_of` refuses an unknown value by name instead, and the
    # catalog test pins the values.
    boxes_from: str = "detector"
    # The older spelling of `boxes_from: "full_image"`. Input only: app
    # code reads `boxes_from`. It stays in the catalog on the models that
    # carry it, because app versions from before `boxes_from` read this
    # key, and it is mapped below so a manifest that has only the old key
    # still means the same thing.
    full_image_cls: bool = False
    # Pictures of what the model was trained on, shown in the model info
    # sheet: at most four, each a URL with a credit line. The files live
    # in the model's HuggingFace repo, resized, never in the app. Only an
    # image from the training data itself (or the same camera setup) goes
    # in, under a licence that allows showing it with credit, so a model
    # whose data is closed simply has none. The catalog test pins the
    # shape and the cap.
    example_images: list["ExampleImage"] | None = None
    # The month the developer released this version, "YYYY-MM". Shown in
    # the model sheet and, by hand, at the end of `description_short`; the
    # catalog test pins that the two agree. Month precision by decision:
    # a day is known for most models but not all, and a month is what a
    # user wants to know at a glance. Empty when nobody could find one.
    release_date: str | None = None

    # Detection-specific. The two fields answer different questions, so a
    # detector that needs both declares both; the catalog test pins that
    # they agree.
    #
    # `classes`: **what this detector finds.** Every detector declares it.
    # The catalog test enforces that, not Pydantic, which cannot: this
    # schema is shared with classifiers and embedders, which have none.
    # **Lookup and display only**: nothing in the detection or ingest path
    # reads it, because the run's own JSON carries the authoritative
    # `detection_categories` map and `json_pipeline` refuses an id that map
    # never declared. It exists so the app can say what a detector finds
    # before it has ever been run, which is what the label picker needs: it
    # used to offer a hardcoded Animal / Person / Vehicle, so on a
    # SharkTrack project the only category you could apply was "animal",
    # overwriting the box's real "elasmobranch".
    classes: list[str] | None = None
    # `class_mapping`: **which id it emits for each of those classes**, and
    # only for a model the megadetector package cannot name on its own.
    # SharkTrack is the case: a plain ultralytics checkpoint, where
    # `PTDetector` otherwise asserts class indices in {0,1,2} and adds one,
    # which would store every shark as "animal". The ids are the model's
    # own, from zero. Unlike `classes` this one **is** read by the detection
    # path: it is handed to the package as `--class_mapping_filename`, which
    # also switches it to the model's native class indices, and it is what
    # lands in the run's `detection_categories`. Omitted by the
    # MegaDetectors, whose classes the package knows, and by the RF-DETR
    # fish detectors, which carry their names on the detector object. A
    # model that sets it must also carry a matching `model_type` in the
    # metadata embedded in its weights; see "Every detector loads through
    # the megadetector package" in DEVELOPERS.md for why, and for what
    # happens when it does not.
    class_mapping: dict[str, str] | None = None
    # `domain`: **what footage this model is for**, `camera_trap` or
    # `underwater`. Every detector and every classifier declares it (the
    # catalog test enforces that, like `classes`); embedders work on any
    # crop and declare none. Three readers: the track post-filter's values
    # (`app/ml/track_filter.py`, from the detector), the user's data type,
    # which offers only the models of the chosen type, and
    # the project API, which refuses a detector and a classifier from
    # different domains (`routers/projects.py`). A plain string on
    # purpose: a value this schema rejected would make ManifestManager
    # skip the whole model silently; `track_filter_for` refuses an unknown
    # value by name instead, and the catalog test pins the values.
    domain: str | None = None
    # `primary_class`: **the class a species belongs to**, one of `classes`:
    # "animal" for a MegaDetector, "fish" for the Community Fish Detector,
    # "elasmobranch" for SharkTrack. A box drawn by hand and a species
    # added by hand on the Counts page get it as their category, and a
    # person or vehicle box relabelled to a species moves to it. Explicit
    # rather than derived, because the app cannot tell from a class name
    # alone which one a species belongs under. Every detector declares it
    # (the catalog test enforces that); read through `primary_class_of`.
    primary_class: str | None = None

    # Embedding-specific
    embedding_dim: int | None = None  # 384, 768, or 1024
    input_size: int | None = None  # e.g., 224
    torch_hub_model: str | None = None  # e.g., "dinov2_vits14" (for architecture loading)

    @model_validator(mode="after")
    def _full_image_cls_is_a_box_source(self) -> "ModelManifest":
        if self.full_image_cls and self.boxes_from == "detector":
            self.boxes_from = "full_image"
        return self

    class Config:
        """Pydantic config."""

        json_schema_extra = {
            "example": {
                "model_id": "MD5A-0-0",
                "friendly_name": "MegaDetector 5a",
                "emoji": "🔍",
                "env": "megadetector",
                "model_fname": "md_v5a.0.0.pt",
                "hf_repo": "Addax-Data-Science/MD5A-0-0",
                "description": "MegaDetector v5a for animal detection in camera trap images",
                "developer": "Dan Morris",
                "license": "MIT",
                "info_url": "https://github.com/agentmorris/MegaDetector",
                "min_app_version": "0.1.0",
            }
        }
