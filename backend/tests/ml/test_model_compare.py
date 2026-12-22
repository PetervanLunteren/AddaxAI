"""The model comparison (#151) on hand-made results files.

Each test builds the two files one detection run would give, box ``j``
of image ``i`` the same box on both sides, and reads the per-level
counts and the label pairs.
"""

import pytest

from app.ml.model_compare import compare_results, describe_labels

# name -> 7-token description, as taxonomy.csv or the rollup writes it.
TAXONOMY = {
    "red fox": "red fox;mammalia;carnivora;canidae;vulpes;vulpes;red fox",
    "vulpes species": "vulpes species;mammalia;carnivora;canidae;vulpes;;vulpes species",
    "canidae": "canidae;mammalia;carnivora;canidae;;;canidae",
    "wild cat": "wild cat;mammalia;carnivora;felidae;felis;silvestris;wild cat",
    "roe deer": "roe deer;mammalia;cetartiodactyla;cervidae;capreolus;capreolus;roe deer",
    "animal": "animal;;;;;;animal",
}
LEVELS = ["class", "order", "family", "genus", "species"]


def results(boxes_per_image, labels=TAXONOMY):
    """A results file: per image a list of (label or None, conf) boxes,
    or for a video (label, conf, track_id, frame) boxes."""
    names = list(labels)
    images = []
    for i, boxes in enumerate(boxes_per_image):
        dets = []
        for box in boxes:
            label, conf = box[0], box[1]
            det = {"category": "1", "conf": conf, "bbox": [0.1, 0.1, 0.2, 0.2]}
            if label is not None:
                det["classifications"] = [[str(names.index(label) + 1), 0.9]]
            if len(box) == 4:
                det["track_id"], det["frame_number"] = box[2], box[3]
            dets.append(det)
        images.append({"file": f"img{i}.jpg", "detections": dets})
    return {
        "images": images,
        "detection_categories": {"1": "animal", "2": "person", "3": "vehicle"},
        "classification_categories": {str(n + 1): name for n, name in enumerate(names)},
        "classification_category_descriptions": {
            str(n + 1): labels[name] for n, name in enumerate(names)
        },
    }


def compare(a_boxes, b_boxes, list_ranks_b=None, labels_b=TAXONOMY):
    a, b = results(a_boxes), results(b_boxes, labels_b)
    return compare_results(a, describe_labels(a), b, describe_labels(b, list_ranks_b))


def levels(result):
    """Per level (named_a, named_b, named_both, agree)."""
    return {
        row["level"]: (row["named_a"], row["named_b"], row["named_both"], row["agree"])
        for row in result["levels"]
    }


def label(side):
    return side and side["label"]


def pairs(result):
    return {
        (label(p["a"]), label(p["b"])): (p["count"], p["lowest_agreeing_level"])
        for p in result["pairs"]
    }


def test_the_same_species_agrees_on_every_level():
    result = compare([[("red fox", 0.9)]], [[("red fox", 0.8)]])

    assert result["boxes"] == 1
    assert levels(result) == {lvl: (1, 1, 1, 1) for lvl in LEVELS}
    assert pairs(result) == {("red fox", "red fox"): (1, "species")}


def test_a_less_specific_side_is_not_a_disagreement():
    result = compare([[("red fox", 0.9)]], [[("vulpes species", 0.9)]])

    assert levels(result)["genus"] == (1, 1, 1, 1)
    assert levels(result)["species"] == (1, 0, 0, 0)
    assert pairs(result) == {("red fox", "vulpes species"): (1, "genus")}


def test_a_different_family_agrees_only_above_it():
    result = compare([[("red fox", 0.9)]], [[("wild cat", 0.9)]])

    assert levels(result)["order"] == (1, 1, 1, 1)
    assert levels(result)["family"] == (1, 1, 1, 0)
    assert levels(result)["genus"] == (1, 1, 1, 0)
    assert pairs(result) == {("red fox", "wild cat"): (1, "order")}


def test_a_different_order_breaks_agreement_on_every_level_below():
    """Agreement at a level needs every level above it equal too."""
    result = compare([[("red fox", 0.9)]], [[("roe deer", 0.9)]])

    assert [levels(result)[lvl][3] for lvl in LEVELS] == [1, 0, 0, 0, 0]


def test_an_equal_genus_under_a_different_family_does_not_agree():
    """Two taxonomies can file one genus under different families; the
    genus name alone is not agreement."""
    other = {"red fox": "red fox;mammalia;carnivora;vulpidae;vulpes;vulpes;red fox"}
    result = compare([[("red fox", 0.9)]], [[("red fox", 0.9)]], labels_b=other)

    assert [levels(result)[lvl][3] for lvl in LEVELS] == [1, 1, 0, 0, 0]
    assert pairs(result) == {("red fox", "red fox"): (1, "order")}


def test_a_box_without_a_label_is_named_by_one_side_only():
    result = compare([[("red fox", 0.9)]], [[(None, 0.9)]])

    assert levels(result)["class"] == (1, 0, 0, 0)
    assert pairs(result) == {("red fox", None): (1, None)}


def test_a_label_without_ranks_names_no_level():
    result = compare([[("animal", 0.9)]], [[("red fox", 0.9)]])

    assert levels(result)["class"] == (0, 1, 0, 0)
    assert pairs(result) == {("animal", "red fox"): (1, None)}


def test_a_rolled_up_label_is_read_from_its_description():
    result = compare([[("red fox", 0.9)]], [[("canidae", 0.9)]])

    assert levels(result)["family"] == (1, 1, 1, 1)
    assert levels(result)["genus"] == (1, 0, 0, 0)
    assert pairs(result) == {("red fox", "canidae"): (1, "family")}


def test_a_taxa_list_label_takes_the_taxon_its_rows_share():
    """A taxa list label has no taxonomy.csv line: its ranks come from the
    rows, passed in as ``list_ranks``."""
    labels_b = {"fox": "fox;;;;;;fox"}
    list_ranks = {
        "fox": {"class": "mammalia", "order": "carnivora", "family": "canidae", "genus": "vulpes"}
    }

    result = compare([[("red fox", 0.9)]], [[("fox", 0.9)]], list_ranks, labels_b)

    assert levels(result)["genus"] == (1, 1, 1, 1)
    assert pairs(result) == {("red fox", "fox"): (1, "genus")}


def test_each_side_of_a_pair_has_its_names_and_ranks():
    labels_b = {"red_fox": "red_fox;mammalia;carnivora;canidae;vulpes;vulpes;red_fox"}

    pair = compare([[("canidae", 0.9)]], [[("red_fox", 0.9)]], labels_b=labels_b)["pairs"][0]

    assert pair["a"] == {
        "label": "canidae",
        "common_name": "Canidae",
        "scientific_name": "Canidae",
        "ranks": {"class": "mammalia", "order": "carnivora", "family": "canidae"},
    }
    assert pair["b"] == {
        "label": "red_fox",
        "common_name": "Red fox",
        "scientific_name": "V. vulpes",
        "ranks": {
            "class": "mammalia",
            "order": "carnivora",
            "family": "canidae",
            "genus": "vulpes",
            "species": "vulpes",
        },
    }


def test_a_label_of_the_kingdom_is_animalia_as_in_the_app():
    """The rollup's "animal", and a taxa list label over a mammal and a
    bird. A blank is no animal and keeps its own name."""
    labels_b = {"mammal or bird": "mammal or bird;;;;;;mammal or bird"}
    list_ranks = {"mammal or bird": {}}

    pair = compare([[("animal", 0.9)]], [[("mammal or bird", 0.9)]], list_ranks, labels_b)["pairs"][
        0
    ]
    blank = describe_labels(results([], {"blank": "blank;;;;;;blank"}))["blank"]

    assert pair["a"]["scientific_name"] == "Animalia"
    assert pair["b"]["scientific_name"] == "Animalia"
    assert blank["scientific_name"] == "Blank"


def test_a_video_counts_one_box_per_track_at_its_card():
    """Two tracks in one clip, three frames each: two compared boxes,
    each the track's most confident frame (its card)."""
    clip = [
        ("red fox", 0.6, 1, 0),
        ("red fox", 0.95, 1, 3),
        ("red fox", 0.7, 1, 6),
        ("roe deer", 0.8, 2, 0),
        ("roe deer", 0.8, 2, 3),
        ("roe deer", 0.6, 2, 6),
    ]
    result = compare([clip], [clip])

    assert result["boxes"] == 2
    assert levels(result)["species"] == (2, 2, 2, 2)
    examples = {label(p["a"]): p["examples"] for p in result["pairs"]}
    # Fox: the 0.95 frame. Deer: a tie, the earliest frame.
    assert examples["red fox"] == [{"image": 0, "box": 1, "file": "img0.jpg"}]
    assert examples["roe deer"] == [{"image": 0, "box": 3, "file": "img0.jpg"}]


def test_boxes_below_the_counting_threshold_are_not_compared():
    result = compare(
        [[("red fox", 0.9), ("wild cat", 0.3)]], [[("red fox", 0.9), ("red fox", 0.3)]]
    )

    assert result["boxes"] == 1
    assert pairs(result) == {("red fox", "red fox"): (1, "species")}


def test_examples_are_the_most_confident_boxes_of_a_pair():
    boxes = [("red fox", c) for c in (0.6, 0.9, 0.7, 0.8)]
    result = compare([boxes], [boxes])

    assert [e["box"] for e in result["pairs"][0]["examples"]] == [1, 3, 2]


def test_files_from_two_detections_are_refused():
    a = results([[("red fox", 0.9)]])
    b = results([[("red fox", 0.9), ("red fox", 0.8)]])

    with pytest.raises(ValueError):
        compare_results(a, describe_labels(a), b, describe_labels(b))
