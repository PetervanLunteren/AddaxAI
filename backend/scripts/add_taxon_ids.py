#!/usr/bin/env python3
"""
Add the `taxon_id` column to existing taxonomy.csv files.

Every class gets the Catalogue of Life id of the scientific name its row
states, written as "col:T56G" (the form Camtrap DP uses in `taxonID`).
AddaxAI Connect writes the column to its Camtrap DP export. The desktop
app reads the file by column name and ignores it.

This file also holds the lookup itself, which resolve_taxonomy_gbif.py
imports, so a new model gets its ids by the same rules.

The rules
---------
The name of a row comes from its rank columns, never from `model_class`:
"Genus species" when both are filled, otherwise the lowest filled rank of
genus, family, order, class. A row with no rank filled (empty, vehicle)
has no name and gets no id. The classes the app throws away
(NON_LABEL_CLASSES) get none either.

Each name is asked once, at GBIF's v2 matcher against the Catalogue of
Life checklist, restricted to animals. The row's class goes with the
name, because a name alone is often not one taxon: `Vulpes` is the fox
genus and a subgenus of flies, `Agelaius phoeniceus` a blackbird and a
mite. Asked without it GBIF refuses to choose, and 42 names as plain as
`Mustela`, `Gallus` and `Squamata` came back without a match (7 December
2026). The row's rank does not go with it. That was tried and made GBIF
prefer a record of that rank over the accepted one: the domestic goose
(`Anser anser domesticus`) got a stray subspecies record that Catalogue
of Life files as a synonym of the domestic duck, where the accepted
record is a form. The answer gives an id only when all of this holds:

- the match is EXACT. A fuzzy match or a match at a higher rank leaves the
  cell empty.
- the name GBIF matched is the name the row states.

The id is the one of the stated name, also when Catalogue of Life calls it
a synonym. `Ovis orientalis musimon` (mouflon) is a synonym of `Ovis
aries`, and following it would give the mouflon the id of the sheep.

What is reported for review
---------------------------
Every row without an id that states a name, every synonym, and every row
whose own columns disagree with the match: another rank than the row has,
or a class, order, family or genus that is not in the lineage GBIF gives.
The last one catches a wrong rank column, and it also fires where the
file and Catalogue of Life use another name for the same group
("erinaceomorpha" and "eulipotyphla"). Those are for a person to read,
the id is written either way. The genus of a synonym is not compared:
GBIF gives the lineage of the accepted name, which has another genus more
often than not.

The file
--------
Written to an output folder, never in place. Every column and value stays
as it is, `taxon_id` goes last, and the line endings are kept. A file that
already has the column keeps its ids: only empty cells are filled, unless
`--redo` is given. The output is UTF-8 without a byte order mark, because
the app skips every row of a file that has one.

Usage
-----
    cd backend
    venv/bin/python scripts/add_taxon_ids.py --out out/ \\
        in/EUR-DF-v1-5/taxonomy.csv in/NAM-ADS-v1/taxonomy.csv

Each file lands in `<out>/<name of its folder>/<its name>`.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.ml.label_exclusion import is_non_label  # noqa: E402

TAXON_ID_COLUMN = "taxon_id"
ID_PREFIX = "col:"

MATCH_URL = "https://api.gbif.org/v2/species/match"
# The Catalogue of Life checklist in GBIF. Its keys are the ids we write.
CHECKLIST_KEY = "7ddf754f-d193-4cc9-b351-99906754a03b"

# Coarse to fine. The species column is handled apart: it only counts
# together with the genus.
_RANKS_ABOVE_SPECIES = ["class", "order", "family", "genus"]

# (name, class) -> GBIF's answer. The two together are one question.
Question = tuple[str, str]
Fetch = Callable[[str, str], dict[str, Any]]
Note = tuple[str, str]


def scientific_name(row: dict[str, str]) -> tuple[str, str] | None:
    """
    The scientific name a row states and its rank, or None without one.

    The same rule as `_scientific` in AddaxAI Connect
    (shared/shared/classification_models.py), so the id belongs to the
    name Connect writes next to it. The species cell can hold two words
    ("lupus familiaris"), which makes the row a subspecies.
    """
    genus = (row.get("genus") or "").strip()
    species = (row.get("species") or "").strip()
    if genus and species:
        rank = "species" if len(species.split()) == 1 else "subspecies"
        return f"{genus.capitalize()} {species.lower()}", rank
    for rank in reversed(_RANKS_ABOVE_SPECIES):
        value = (row.get(rank) or "").strip()
        if value:
            return value.capitalize(), rank
    return None


def fetch_match(name: str, taxon_class: str) -> dict[str, Any]:
    """Ask GBIF for one name in a class. A failed request stops the run."""
    params = {"scientificName": name, "kingdom": "Animalia", "checklistKey": CHECKLIST_KEY}
    if taxon_class:
        params["class"] = taxon_class
    query = urllib.parse.urlencode(params)
    with urllib.request.urlopen(f"{MATCH_URL}?{query}", timeout=30) as response:
        answer: dict[str, Any] = json.load(response)
    return answer


def judge(row: dict[str, str], name: str, rank: str, answer: dict[str, Any]) -> tuple[str, str]:
    """
    Turn GBIF's answer for a row's name into (taxon_id, note).

    The id is empty when the answer is not good enough. The note is empty
    when there is nothing to review.
    """
    usage = answer.get("usage") or {}
    match_type = (answer.get("diagnostics") or {}).get("matchType") or "NONE"
    matched = usage.get("canonicalName") or ""

    if match_type != "EXACT" or not usage.get("key"):
        found = f", GBIF found {matched!r}" if matched else ""
        return "", f"no id: {match_type} match for {name!r}{found}"
    if matched.lower() != name.lower():
        return "", f"no id: asked {name!r}, GBIF matched {matched!r}"

    notes: list[str] = []
    synonym = bool(answer.get("synonym"))
    if synonym:
        accepted = (answer.get("acceptedUsage") or {}).get("canonicalName") or "another name"
        notes.append(f"synonym of {accepted!r}")

    matched_rank = (usage.get("rank") or "").lower()
    if matched_rank != rank:
        notes.append(f"the row is a {rank}, GBIF matched a {matched_rank or 'taxon without rank'}")

    lineage = {
        (step.get("rank") or "").lower(): (step.get("name") or "").lower()
        for step in answer.get("classification") or []
    }
    for above in _RANKS_ABOVE_SPECIES:
        stated = (row.get(above) or "").strip().lower()
        if above == "genus" and synonym:
            continue
        if stated and stated not in lineage.values():
            theirs = lineage.get(above) or "none"
            notes.append(f"{above} is {stated!r} in the file, {theirs!r} at GBIF")

    return f"{ID_PREFIX}{usage['key']}", "; ".join(notes)


def fill_taxon_ids(
    rows: list[dict[str, str]],
    fetch: Fetch = fetch_match,
    cache: dict[Question, dict[str, Any]] | None = None,
    redo: bool = False,
) -> list[Note]:
    """
    Set `taxon_id` on every row, in place. Returns the rows to review as
    (model_class, note).

    A cell that already holds an id is kept, unless `redo`. Pass one
    `cache` to several calls to ask each question once across files.
    """
    answers = cache if cache is not None else {}
    notes: list[Note] = []
    for row in rows:
        if (row.get(TAXON_ID_COLUMN) or "").strip() and not redo:
            continue
        row[TAXON_ID_COLUMN] = ""
        stated = scientific_name(row)
        if stated is None or is_non_label(row.get("model_class")):
            continue
        name, rank = stated
        question = (name, (row.get("class") or "").strip().capitalize())
        if question not in answers:
            answers[question] = fetch(*question)
        row[TAXON_ID_COLUMN], note = judge(row, name, rank, answers[question])
        if note:
            notes.append((row.get("model_class") or "", f"{name}: {note}"))
    return notes


def add_to_text(
    text: str,
    fetch: Fetch = fetch_match,
    cache: dict[Question, dict[str, Any]] | None = None,
    redo: bool = False,
) -> tuple[str, list[Note]]:
    """
    Return the text of a taxonomy.csv with `taxon_id` filled, and the rows
    to review. Columns, values and line endings are kept.
    """
    table = list(csv.reader(io.StringIO(text, newline="")))
    if not table:
        raise ValueError("the file is empty")
    header, body = table[0], table[1:]

    if "model_class" not in header:
        raise ValueError(f"no `model_class` column. Columns seen: {header}")
    if len(set(header)) != len(header):
        raise ValueError(f"a column name is used twice: {header}")
    for number, cells in enumerate(body, start=2):
        if len(cells) != len(header):
            raise ValueError(f"line {number} has {len(cells)} fields, the header has {len(header)}")
        if any("\n" in cell or "\r" in cell for cell in cells):
            raise ValueError(f"line {number} has a line break inside a field")

    if TAXON_ID_COLUMN not in header:
        header = [*header, TAXON_ID_COLUMN]
    rows = [dict(zip(header, cells, strict=False)) for cells in body]
    notes = fill_taxon_ids(rows, fetch, cache, redo)

    out = io.StringIO(newline="")
    line_ending = "\r\n" if "\r\n" in text else "\n"
    writer = csv.DictWriter(out, fieldnames=header, lineterminator=line_ending)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue(), notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Add the taxon_id column to existing taxonomy.csv files."
    )
    parser.add_argument("files", nargs="+", type=Path, help="taxonomy.csv files to read.")
    parser.add_argument(
        "--out", required=True, type=Path,
        help="Output folder. Each file lands in <out>/<name of its folder>/<its name>.",
    )
    parser.add_argument(
        "--redo", action="store_true",
        help="Look every row up again, also the rows that already have an id.",
    )
    args = parser.parse_args(argv)

    targets = {path: args.out / path.resolve().parent.name / path.name for path in args.files}
    if len(set(targets.values())) != len(targets):
        raise SystemExit("Two input files would be written to the same output file.")
    for source, target in targets.items():
        if target.resolve() == source.resolve():
            raise SystemExit(f"Refusing to write {source} in place.")

    cache: dict[Question, dict[str, Any]] = {}
    review: dict[Path, list[Note]] = {}
    for source, target in targets.items():
        # utf-8-sig drops a byte order mark, so the output never has one.
        text = source.read_bytes().decode("utf-8-sig")
        try:
            new_text, notes = add_to_text(text, cache=cache, redo=args.redo)
        except ValueError as e:
            raise SystemExit(f"{source}: {e}") from e
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(new_text.encode("utf-8"))
        review[target] = notes
        print(f"Wrote {target}", file=sys.stderr)

    print(f"\n{len(cache)} questions asked at GBIF.")
    for target, notes in review.items():
        if notes:
            print(f"\n{target}: {len(notes)} row(s) to review")
            for model_class, note in notes:
                print(f"  {model_class:40s}  {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
