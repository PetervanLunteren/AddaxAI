"""
Compare what two species models say about the same boxes (#151).

Both results files come from one detection run, copied and classified
once per model, so box ``j`` of image ``i`` is the same box on both
sides. The comparison pairs boxes by that position and reads each
side's top label.

Labels are compared by taxonomy, never by name: "red fox" and "fox" are
the same animal, and "bird" against "american crow" is not a
disagreement. So per level (class to species) the counts are: named by
A, named by B, named by both, and agreeing at that level and every level
above it. Per label pair: the count, and the lowest level the two agree
on. Pure: no files, no database.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from app.core.confidence import DEFAULT_COUNTING_THRESHOLD
from app.ml.json_utils import extract_wildlife_detections
from app.ml.taxonomic_rollup import (
    TAXONOMY_LEVELS,
    format_common_name,
    format_scientific_name_from_taxonomy_row,
)

# How many boxes per label pair the result names, for the crops.
EXAMPLES_PER_PAIR = 3

Ranks = dict[str, str]


def _describe(label: str, ranks: Ranks, *, listed: bool = False) -> dict[str, Any]:
    """A label with its names, written as the app's label rows have them,
    and its ranks. The kingdom is "Animalia" there, for the rollup's
    "animal" and for a taxa list label whose rows share no class. A
    results file does not carry the variant ("adult"), so classes that
    differ only in it share a scientific name; the common name has it."""
    if not ranks and (listed or label == "animal"):
        scientific_name = "Animalia"
    else:
        scientific_name = format_scientific_name_from_taxonomy_row(
            label,
            ranks.get("genus"),
            ranks.get("species"),
            ranks.get("family"),
            ranks.get("order"),
            ranks.get("class"),
        )
    return {
        "label": label,
        "common_name": format_common_name(label),
        "scientific_name": scientific_name,
        "ranks": ranks,
    }


def describe_labels(
    md_results: dict, list_ranks: dict[str, Ranks] | None = None
) -> dict[str, dict[str, Any]]:
    """Every label in a results file by name: ``label``, ``common_name``,
    ``scientific_name`` and ``ranks`` (only the levels it names).

    A model's own class and a rolled-up label carry it in their
    description (``name;class;order;family;genus;species;name``, from
    taxonomy.csv or the rollup). A taxa list label carries the taxon its
    rows share (``shared_taxa``), passed in as ``list_ranks``. A label
    with no ranks (blank, "animal") names no level.
    """
    descriptions = md_results.get("classification_category_descriptions") or {}
    result: dict[str, dict[str, Any]] = {}
    for cid, name in (md_results.get("classification_categories") or {}).items():
        if list_ranks and name in list_ranks:
            result[name] = _describe(name, dict(list_ranks[name]), listed=True)
            continue
        # Merged categories join their taxa with "|"; one is enough here,
        # as in `add_taxa_list_ancestor_rows`.
        tokens = (descriptions.get(cid) or "").split("|")[0].split(";")
        ranks = tokens[1:6] if len(tokens) == 7 else []
        pairs = zip(TAXONOMY_LEVELS, ranks, strict=False)
        result[name] = _describe(name, {lvl: value.lower() for lvl, value in pairs if value})
    return result


def _items(md_results: dict, threshold: float) -> list[tuple[int, int]]:
    """The animal boxes to compare, as (image index, box index): every box
    of a photo at or above ``threshold``, and one per track for a video,
    the track's card (its most confident box, earliest frame on a tie,
    as `summarise_tracks` picks it). After the track vote every box of a
    track has the same label, so the card speaks for the whole animal."""
    cards: dict[tuple[int, int], tuple[float, int, int]] = {}
    items: list[tuple[int, int]] = []
    for img_idx, det_idx, det in extract_wildlife_detections(md_results, min_confidence=threshold):
        track_id = det.get("track_id")
        if track_id is None or det.get("frame_number") is None:
            items.append((img_idx, det_idx))
            continue
        key = (img_idx, int(track_id))
        rank = (-float(det["conf"]), int(det["frame_number"]), det_idx)
        if key not in cards or rank < cards[key]:
            cards[key] = rank
    items += [(img_idx, rank[2]) for (img_idx, _), rank in cards.items()]
    return sorted(items)


def _top_label(det: dict, categories: dict[str, str]) -> str | None:
    """The box's label: its highest-scored class, or None when unnamed."""
    classifications = det.get("classifications") or []
    if not classifications:
        return None
    class_id, _ = max(classifications, key=lambda pair: float(pair[1]))
    return categories.get(str(class_id))


def lowest_agreeing_level(a: Ranks, b: Ranks) -> str | None:
    """The deepest level both name and agree on, with every level above
    it equal too (a level neither names counts as equal). None when they
    do not agree on the class."""
    lowest = None
    for lvl in TAXONOMY_LEVELS:
        if a.get(lvl) != b.get(lvl):
            break
        if lvl in a:
            lowest = lvl
    return lowest


def compare_results(
    results_a: dict,
    labels_a: dict[str, dict[str, Any]],
    results_b: dict,
    labels_b: dict[str, dict[str, Any]],
    *,
    threshold: float = DEFAULT_COUNTING_THRESHOLD,
) -> dict[str, Any]:
    """Compare two results files of the same detection run.

    ``labels_a`` / ``labels_b`` are each side's `describe_labels`. Returns
    ``boxes`` (how many were compared), ``levels`` (per level: named by
    A, by B, by both, and agreeing) and ``pairs`` (per label pair, most
    frequent first: ``a`` and ``b``, each side's label as
    `describe_labels` has it or None for an unnamed box, the count, the
    lowest agreeing level, and up to EXAMPLES_PER_PAIR boxes, the most
    confident first, by image and box index for the crop endpoint).

    Raises ValueError when the two files do not hold the same boxes.
    """
    images_a = results_a.get("images") or []
    images_b = results_b.get("images") or []
    if len(images_a) != len(images_b) or any(
        ia["file"] != ib["file"]
        or len(ia.get("detections") or []) != len(ib.get("detections") or [])
        for ia, ib in zip(images_a, images_b, strict=True)
    ):
        raise ValueError("The two results files do not come from the same detection")

    categories_a = results_a.get("classification_categories") or {}
    categories_b = results_b.get("classification_categories") or {}
    levels = {
        lvl: {"named_a": 0, "named_b": 0, "named_both": 0, "agree": 0} for lvl in TAXONOMY_LEVELS
    }
    pairs: dict[tuple[str | None, str | None], list[tuple[float, int, int]]] = defaultdict(list)

    items = _items(results_a, threshold)
    for img_idx, det_idx in items:
        det_a = images_a[img_idx]["detections"][det_idx]
        det_b = images_b[img_idx]["detections"][det_idx]
        label_a = _top_label(det_a, categories_a)
        label_b = _top_label(det_b, categories_b)
        a = labels_a[label_a]["ranks"] if label_a else {}
        b = labels_b[label_b]["ranks"] if label_b else {}
        agreeing = True
        for lvl in TAXONOMY_LEVELS:
            counts = levels[lvl]
            counts["named_a"] += lvl in a
            counts["named_b"] += lvl in b
            both = lvl in a and lvl in b
            counts["named_both"] += both
            agreeing = agreeing and a.get(lvl) == b.get(lvl)
            counts["agree"] += both and agreeing
        pairs[(label_a, label_b)].append((float(det_a["conf"]), img_idx, det_idx))

    pair_rows = []
    for (label_a, label_b), boxes in sorted(
        pairs.items(), key=lambda pair: (-len(pair[1]), pair[0][0] or "", pair[0][1] or "")
    ):
        boxes.sort(key=lambda box: (-box[0], box[1], box[2]))
        side_a = labels_a[label_a] if label_a else None
        side_b = labels_b[label_b] if label_b else None
        pair_rows.append(
            {
                "a": side_a,
                "b": side_b,
                "count": len(boxes),
                "lowest_agreeing_level": lowest_agreeing_level(
                    side_a["ranks"] if side_a else {}, side_b["ranks"] if side_b else {}
                ),
                "examples": [
                    {"image": img_idx, "box": det_idx, "file": images_a[img_idx]["file"]}
                    for _, img_idx, det_idx in boxes[:EXAMPLES_PER_PAIR]
                ],
            }
        )

    return {
        "boxes": len(items),
        "levels": [{"level": lvl, **levels[lvl]} for lvl in TAXONOMY_LEVELS],
        "pairs": pair_rows,
    }
