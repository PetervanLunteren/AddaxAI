"""
Tests for scripts/add_taxon_ids.py.

Nothing hits the network: GBIF's answers are stubbed, shaped like the real
v2 answers of 6 December 2026. The rules pinned here are ours, not GBIF's:
which name a row states, when an answer gives an id, and that a file comes
out with everything it went in with.
"""

import csv
import io
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import resolve_taxonomy_gbif  # noqa: E402
from add_taxon_ids import (  # noqa: E402
    add_to_text,
    fill_taxon_ids,
    judge,
    scientific_name,
)

from app.ml.taxonomy_parser import parse_taxonomy_csv  # noqa: E402

RED_DEER = {
    "model_class": "red deer", "class": "mammalia", "order": "artiodactyla",
    "family": "cervidae", "genus": "cervus", "species": "elaphus",
}


def _answer(
    key: str = "T56G",
    name: str = "Cervus elaphus",
    rank: str = "SPECIES",
    match_type: str = "EXACT",
    synonym: bool = False,
    lineage: tuple[tuple[str, str], ...] = (
        ("CLASS", "Mammalia"), ("ORDER", "Artiodactyla"),
        ("FAMILY", "Cervidae"), ("GENUS", "Cervus"),
    ),
    **extra: Any,
) -> dict[str, Any]:
    return {
        "usage": {"key": key, "canonicalName": name, "rank": rank},
        "classification": [{"rank": r, "name": n} for r, n in lineage],
        "diagnostics": {"matchType": match_type},
        "synonym": synonym,
        **extra,
    }


def _never(name: str, rank: str, taxon_class: str) -> dict[str, Any]:
    raise AssertionError(f"GBIF was asked for {name!r}")


def _red_deer(name: str, rank: str, taxon_class: str) -> dict[str, Any]:
    return _answer()


# The name a row states


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"genus": "cervus", "species": "elaphus"}, ("Cervus elaphus", "species")),
        ({"genus": "CANIS", "species": "Lupus Familiaris"},
         ("Canis lupus familiaris", "subspecies")),
        ({"class": "mammalia", "family": "mustelidae"}, ("Mustelidae", "family")),
        ({"class": "aves"}, ("Aves", "class")),
        # A species without its genus is not a name. The lowest full rank is.
        ({"order": "rodentia", "species": "rattus"}, ("Rodentia", "order")),
        ({"model_class": "vehicle"}, None),
    ],
)
def test_the_name_comes_from_the_rank_columns(row, expected):
    assert scientific_name(row) == expected


def test_the_class_name_is_never_the_name():
    """`bos_taurus` as a class name says nothing: the rank columns do."""
    assert scientific_name({"model_class": "bos_taurus"}) is None


# When an answer gives an id


def test_an_exact_match_gives_the_prefixed_id_and_nothing_to_review():
    assert judge(RED_DEER, "Cervus elaphus", "species", _answer()) == ("col:T56G", "")


@pytest.mark.parametrize("match_type", ["FUZZY", "HIGHERRANK", "VARIANT", "NONE"])
def test_only_an_exact_match_counts(match_type):
    taxon_id, note = judge(
        RED_DEER, "Cervus elaphus", "species", _answer(match_type=match_type)
    )
    assert taxon_id == ""
    assert match_type in note


def test_an_answer_for_another_name_gives_no_id():
    taxon_id, note = judge(
        RED_DEER, "Cervus elaphus", "species", _answer(name="Cervus canadensis")
    )
    assert taxon_id == ""
    assert "Cervus canadensis" in note


def test_a_synonym_keeps_the_id_of_its_own_name():
    """The mouflon is a synonym of the sheep and must not get the sheep's id."""
    mouflon = {
        "model_class": "mouflon", "class": "mammalia", "order": "artiodactyla",
        "family": "bovidae", "genus": "ovis", "species": "orientalis musimon",
    }
    answer = _answer(
        key="MOUFLON", name="Ovis orientalis musimon", rank="SUBSPECIES", synonym=True,
        lineage=(("CLASS", "Mammalia"), ("ORDER", "Artiodactyla"),
                 ("FAMILY", "Bovidae"), ("GENUS", "Ovis")),
        acceptedUsage={"key": "SHEEP", "canonicalName": "Ovis aries"},
    )
    taxon_id, note = judge(mouflon, "Ovis orientalis musimon", "subspecies", answer)
    assert taxon_id == "col:MOUFLON"
    assert note == "synonym of 'Ovis aries'"


def test_the_genus_of_a_synonym_is_not_compared():
    """GBIF gives the lineage of the accepted name: the bison sits under Bos."""
    bison = {**RED_DEER, "family": "bovidae", "genus": "bison", "species": "bonasus"}
    answer = _answer(
        key="LWY7", name="Bison bonasus", synonym=True,
        lineage=(("CLASS", "Mammalia"), ("ORDER", "Artiodactyla"),
                 ("FAMILY", "Bovidae"), ("GENUS", "Bos")),
        acceptedUsage={"canonicalName": "Bos bonasus"},
    )
    assert judge(bison, "Bison bonasus", "species", answer) == (
        "col:LWY7", "synonym of 'Bos bonasus'"
    )


def test_a_lineage_the_file_does_not_state_is_reported_and_keeps_the_id():
    """Catches a name two groups share, and a file with a wrong rank column."""
    row = {**RED_DEER, "family": "bovidae"}
    taxon_id, note = judge(row, "Cervus elaphus", "species", _answer())
    assert taxon_id == "col:T56G"
    assert note == "family is 'bovidae' in the file, 'cervidae' at GBIF"


def test_a_match_at_another_rank_is_reported():
    row = {"model_class": "bird", "class": "aves"}
    answer = _answer(key="X", name="Aves", rank="GENUS", lineage=(("CLASS", "Insecta"),))
    taxon_id, note = judge(row, "Aves", "class", answer)
    assert taxon_id == "col:X"
    assert "the row is a class, GBIF matched a genus" in note
    assert "class is 'aves' in the file, 'insecta' at GBIF" in note


# Which rows are asked


def test_rows_without_a_name_and_thrown_away_classes_are_not_asked():
    rows = [
        {"model_class": "vehicle"},
        # A non-label class, also when someone gave it a taxonomy.
        {"model_class": "empty", "class": "mammalia"},
    ]
    assert fill_taxon_ids(rows, fetch=_never) == []
    assert [row["taxon_id"] for row in rows] == ["", ""]


def test_a_name_is_asked_once_across_files_with_its_rank_and_class():
    """The rank and class tell the fox genus from the flies called Vulpes."""
    asked: list[tuple[str, str, str]] = []

    def fetch(name: str, rank: str, taxon_class: str) -> dict[str, Any]:
        asked.append((name, rank, taxon_class))
        return _answer()

    cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    fill_taxon_ids([dict(RED_DEER), dict(RED_DEER)], fetch=fetch, cache=cache)
    fill_taxon_ids([dict(RED_DEER)], fetch=fetch, cache=cache)
    assert asked == [("Cervus elaphus", "species", "Mammalia")]


def test_a_row_to_review_names_the_class_and_the_name():
    rows = [dict(RED_DEER)]
    notes = fill_taxon_ids(rows, fetch=lambda *question: _answer(match_type="FUZZY"))
    assert notes == [("red deer", "Cervus elaphus: no id: FUZZY match for 'Cervus elaphus', "
                                  "GBIF found 'Cervus elaphus'")]


# The file


CRLF_FILE = (
    "model_class,class,order,family,genus,species,variant,common_name_fr\r\n"
    'red deer,mammalia,artiodactyla,cervidae,cervus,elaphus,,"cerf élaphe, biche"\r\n'
    "vehicle,,,,,,,véhicule\r\n"
)


def test_every_column_value_and_line_ending_is_kept():
    text, notes = add_to_text(CRLF_FILE, fetch=_red_deer)

    assert notes == []
    assert text.count("\r\n") == 3 and "\n" not in text.replace("\r\n", "")
    before = list(csv.reader(io.StringIO(CRLF_FILE, newline="")))
    after = list(csv.reader(io.StringIO(text, newline="")))
    assert after[0] == [*before[0], "taxon_id"]
    assert [row[:-1] for row in after[1:]] == before[1:]
    assert [row[-1] for row in after[1:]] == ["col:T56G", ""]


def test_lf_line_endings_are_kept():
    text, _ = add_to_text(CRLF_FILE.replace("\r\n", "\n"), fetch=_red_deer)
    assert "\r" not in text


def test_an_id_that_is_there_is_kept_and_only_empty_cells_are_filled():
    text = (
        "model_class,class,order,family,genus,species,taxon_id,common_name_nl\n"
        "red deer,mammalia,artiodactyla,cervidae,cervus,elaphus,col:BYHAND,edelhert\n"
        "roe deer,mammalia,artiodactyla,cervidae,cervus,elaphus,,ree\n"
    )
    new_text, _ = add_to_text(text, fetch=_red_deer)
    rows = list(csv.DictReader(io.StringIO(new_text)))

    # The column stays where it was, it is not moved to the end.
    assert new_text.splitlines()[0] == text.splitlines()[0]
    assert [row["taxon_id"] for row in rows] == ["col:BYHAND", "col:T56G"]


def test_redo_looks_every_row_up_again():
    text = (
        "model_class,class,order,family,genus,species,taxon_id\n"
        "red deer,mammalia,artiodactyla,cervidae,cervus,elaphus,col:BYHAND\n"
        "vehicle,,,,,,col:WRONG\n"
    )
    new_text, _ = add_to_text(text, fetch=_red_deer, redo=True)
    assert [row["taxon_id"] for row in csv.DictReader(io.StringIO(new_text))] == ["col:T56G", ""]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty"),
        ("class,order\nmammalia,carnivora\n", "model_class"),
        ("model_class,class,class\nfox,mammalia,mammalia\n", "twice"),
        ("model_class,class\nfox\n", "line 2 has 1 fields"),
        ('model_class,class\n"red\nfox",mammalia\n', "line break inside a field"),
    ],
)
def test_a_file_that_is_not_a_taxonomy_table_stops_the_run(text, message):
    with pytest.raises(ValueError, match=message):
        add_to_text(text, fetch=_never)


def test_the_app_reads_a_file_with_the_new_columns_as_before(tmp_path):
    """The promise behind the whole job: extra columns change nothing here."""
    plain = tmp_path / "plain.csv"
    plain.write_text(
        "model_class,class,order,family,genus,species\n"
        "red deer,mammalia,artiodactyla,cervidae,cervus,elaphus\n"
        "bird,aves,,,,\n"
        "vehicle,,,,,\n",
        encoding="utf-8",
    )
    new_text, _ = add_to_text(plain.read_text(encoding="utf-8"), fetch=_red_deer)
    with_ids = tmp_path / "with_ids.csv"
    with_ids.write_text(new_text, encoding="utf-8")

    assert parse_taxonomy_csv(with_ids) == parse_taxonomy_csv(plain)


# New models


def test_a_new_model_gets_the_column_from_the_same_lookup(tmp_path, monkeypatch):
    """resolve_taxonomy_gbif.py writes taxon_id last, through fill_taxon_ids."""
    source = tmp_path / "names.csv"
    source.write_text(
        "model_class,class,order,family,genus,species\n"
        "red deer,mammalia,artiodactyla,cervidae,cervus,elaphus\n",
        encoding="utf-8",
    )
    target = tmp_path / "taxonomy.csv"
    monkeypatch.setattr(
        resolve_taxonomy_gbif, "fill_taxon_ids",
        lambda rows: [row.update(taxon_id="col:T56G") for row in rows] and [],
    )

    assert resolve_taxonomy_gbif.main([str(source), str(target)]) == 0

    rows = list(csv.reader(target.open(encoding="utf-8", newline="")))
    assert rows[0][0] == "model_class" and rows[0][-1] == "taxon_id"
    assert rows[1][-1] == "col:T56G"
