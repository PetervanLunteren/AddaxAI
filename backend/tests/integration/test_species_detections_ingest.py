"""The results of a species model that detects by itself, once
translated, are stored exactly as a detector plus a crop classifier
would store them: an animal box with a species label.
"""

from app.ml.json_pipeline import load_json_to_database
from app.ml.species_detections import species_boxes_to_classifications
from app.ml.track_vote import vote_tracks
from app.models import Detection, File

from .conftest import build_detection_json, write_json

CATEGORIES = {"0": "wild boar", "1": "person", "2": "roe deer"}


def _load(s, data):
    json_path = write_json(s["artifacts"] / "results.json", data)
    return load_json_to_database(
        json_path,
        s["deployment"].id,
        s["deploy_dir"],
        s["job"].id,
        s["db"],
        artifacts_folder=s["artifacts"],
    )


def test_a_translated_species_box_is_stored_as_an_animal_with_a_label(deployment_scaffold):
    s = deployment_scaffold
    db = s["db"]
    raw = build_detection_json(
        images=[
            {
                "file": "subdir/img_001.jpg",
                "detections": [
                    {"category": "0", "conf": 0.91, "bbox": [0.1, 0.1, 0.2, 0.2]},
                    {"category": "1", "conf": 0.80, "bbox": [0.5, 0.5, 0.2, 0.2]},
                    {"category": "2", "conf": 0.04, "bbox": [0.7, 0.1, 0.1, 0.1]},
                ],
            }
        ],
        detection_categories=CATEGORIES,
    )

    _load(s, species_boxes_to_classifications(raw, classification_gate=0.1))

    photo = db.query(File).filter(File.file_path.like("%img_001.jpg")).one()
    boxes = {
        round(d.confidence, 2): d
        for d in db.query(Detection).filter(Detection.file_id == photo.id)
    }

    boar = boxes[0.91]
    assert boar.category == "animal"
    assert boar.label == "wild boar"
    assert boar.label_confidence == 0.91
    # The model's own answer is kept, so a later correction can be told
    # from it: what the plain-detector route could not do.
    assert boar.original_label == "wild boar"
    assert boar.classification_method == "machine"

    person = boxes[0.80]
    assert person.category == "person"
    assert person.label is None

    # Below the classification gate: an animal nobody named.
    weak = boxes[0.04]
    assert weak.category == "animal"
    assert weak.label is None


def test_a_track_that_mixes_species_gets_one_species_from_the_vote():
    """The tracker links boxes by position, not by class, so one animal
    can be a roe deer on most frames and a wild boar on one. After the
    translation the species are classifications, which is what
    `vote_tracks` reads: the track ends up with one answer."""
    raw = {
        "images": [
            {
                "file": "videos/clip.mp4",
                "frame_rate": 30.0,
                "frames_processed": [0, 10, 20],
                "detections": [
                    {"category": "2", "conf": 0.9, "bbox": [0.1, 0.1, 0.2, 0.2],
                     "frame_number": 0, "track_id": 1},
                    {"category": "0", "conf": 0.4, "bbox": [0.1, 0.1, 0.2, 0.2],
                     "frame_number": 10, "track_id": 1},
                    {"category": "2", "conf": 0.8, "bbox": [0.1, 0.1, 0.2, 0.2],
                     "frame_number": 20, "track_id": 1},
                ],
            }
        ],
        "detection_categories": dict(CATEGORIES),
    }

    results = species_boxes_to_classifications(raw, classification_gate=0.1)
    vote_tracks(results)

    names = results["classification_categories"]
    top_species = {
        names[det["classifications"][0][0]] for det in results["images"][0]["detections"]
    }
    assert top_species == {"roe deer"}
