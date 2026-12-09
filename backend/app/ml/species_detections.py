"""Results of a species model that detects by itself, in the shape the
rest of the app reads.

Such a model (``boxes_from: "self"``) is a detector whose classes are
species: its results file says ``category: "roe deer"`` and carries no
classifications. Everything after detection expects MegaDetector's two
levels instead: a box is an animal, a person or a vehicle, and the
species is a classification on the animal box. This module rewrites the
one into the other, once, right after detection. Nothing downstream
knows the model exists.
"""

from __future__ import annotations

from app.ml.detection import MEGADETECTOR_CATEGORIES
from app.ml.label_exclusion import is_wildlife

_CATEGORY_ID = {name: cat_id for cat_id, name in MEGADETECTOR_CATEGORIES.items()}
_ANIMAL = _CATEGORY_ID["animal"]


def species_boxes_to_classifications(results: dict, classification_gate: float) -> dict:
    """Rewrite ``results`` in place and return it.

    - A class named person or vehicle keeps its box under that category.
    - Every other class is a species: the box becomes an animal, and at
      or above ``classification_gate`` it carries the species as its one
      classification, at the detector's confidence. Below the gate it is
      an animal without a species, the same rule a crop classifier
      follows.
    - ``classification_categories`` numbers the species from "1" in name
      order, as ``merge_json_files`` does.

    A box whose category the run never declared raises, as the ingest
    does: defaulting it to an animal is how a class goes missing unseen.
    """
    own_categories: dict[str, str] = results["detection_categories"]
    species = sorted(name for name in own_categories.values() if is_wildlife(name))
    species_id = {name: str(i) for i, name in enumerate(species, start=1)}

    # `or []` twice: a video the detector could not open has
    # `detections: null`.
    for image in results.get("images") or []:
        for det in image.get("detections") or []:
            if det["category"] not in own_categories:
                raise ValueError(
                    f"{image.get('file')}: detection category {det['category']!r} is not "
                    f"in the run's detection_categories {sorted(own_categories)}"
                )
            name = own_categories[det["category"]]
            if not is_wildlife(name):
                det["category"] = _CATEGORY_ID[name]
                continue
            det["category"] = _ANIMAL
            if det["conf"] >= classification_gate:
                det["classifications"] = [[species_id[name], det["conf"]]]

    results["detection_categories"] = dict(MEGADETECTOR_CATEGORIES)
    results["classification_categories"] = {i: name for name, i in species_id.items()}
    return results
