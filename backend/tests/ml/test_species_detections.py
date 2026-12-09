"""A species model that detects by itself writes its species as detector
classes. `species_boxes_to_classifications` turns that into the shape the
rest of the app reads: an animal, person or vehicle box, with the species
as a classification on the animal box.
"""

import pytest

from app.ml.species_detections import species_boxes_to_classifications

CATEGORIES = {"0": "wild boar", "1": "person", "2": "roe deer", "3": "vehicle"}
GATE = 0.1


def _results(*images):
    return {
        "images": list(images),
        "detection_categories": dict(CATEGORIES),
        "info": {"detector": "pyrvision.pt"},
    }


def _box(category, conf, **extra):
    return {"category": category, "conf": conf, "bbox": [0.1, 0.2, 0.3, 0.4], **extra}


def test_a_species_box_becomes_an_animal_with_that_species():
    out = species_boxes_to_classifications(
        _results({"file": "a.jpg", "detections": [_box("0", 0.9), _box("2", 0.6)]}), GATE
    )

    assert out["detection_categories"] == {"1": "animal", "2": "person", "3": "vehicle"}
    # Numbered from "1" in name order, as merge_json_files numbers them.
    assert out["classification_categories"] == {"1": "roe deer", "2": "wild boar"}
    boar, deer = out["images"][0]["detections"]
    assert boar["category"] == "1"
    assert boar["classifications"] == [["2", 0.9]]
    assert deer["category"] == "1"
    assert deer["classifications"] == [["1", 0.6]]
    # The box and its score are the detector's, untouched.
    assert boar["conf"] == 0.9
    assert boar["bbox"] == [0.1, 0.2, 0.3, 0.4]


def test_person_and_vehicle_keep_their_category_and_get_no_species():
    """A species on a person box would be stored as a label, and a person
    would turn up in the species counts."""
    out = species_boxes_to_classifications(
        _results({"file": "a.jpg", "detections": [_box("1", 0.9), _box("3", 0.8)]}), GATE
    )

    person, vehicle = out["images"][0]["detections"]
    assert person["category"] == "2"
    assert vehicle["category"] == "3"
    assert "classifications" not in person
    assert "classifications" not in vehicle
    # Neither is a species, so neither is in the species list.
    assert set(out["classification_categories"].values()) == {"roe deer", "wild boar"}


def test_a_box_below_the_gate_is_an_animal_without_a_species():
    """The same rule a crop classifier follows: below the classification
    gate a box is kept, but nothing names it."""
    out = species_boxes_to_classifications(
        _results({"file": "a.jpg", "detections": [_box("0", 0.05), _box("0", GATE)]}), GATE
    )

    weak, at_the_gate = out["images"][0]["detections"]
    assert weak["category"] == "1"
    assert "classifications" not in weak
    assert at_the_gate["classifications"] == [["2", GATE]]


def test_video_boxes_keep_their_frame_and_track():
    out = species_boxes_to_classifications(
        _results(
            {
                "file": "clip.mp4",
                "frame_rate": 30.0,
                "frames_processed": [0, 10],
                "detections": [
                    _box("2", 0.7, frame_number=0, track_id=4),
                    _box("0", 0.4, frame_number=10, track_id=4),
                ],
            }
        ),
        GATE,
    )

    clip = out["images"][0]
    assert clip["frame_rate"] == 30.0
    assert clip["frames_processed"] == [0, 10]
    assert [(d["frame_number"], d["track_id"]) for d in clip["detections"]] == [(0, 4), (10, 4)]


def test_files_without_detections_pass_through():
    """An empty photo has an empty list; a video the detector could not
    open has null."""
    out = species_boxes_to_classifications(
        _results(
            {"file": "empty.jpg", "detections": []},
            {"file": "broken.mp4", "detections": None, "failure": "Failure video access"},
        ),
        GATE,
    )

    assert out["images"][0]["detections"] == []
    assert out["images"][1]["detections"] is None
    assert out["classification_categories"] == {"1": "roe deer", "2": "wild boar"}


def test_a_category_the_run_never_declared_is_refused():
    with pytest.raises(ValueError, match="a.jpg.*'9'"):
        species_boxes_to_classifications(
            _results({"file": "a.jpg", "detections": [_box("9", 0.9)]}), GATE
        )


def test_everything_else_in_the_file_is_left_alone():
    results = _results({"file": "a.jpg", "width": 640, "height": 480, "detections": []})
    out = species_boxes_to_classifications(results, GATE)

    assert out is results
    assert out["info"] == {"detector": "pyrvision.pt"}
    assert out["images"][0]["width"] == 640
