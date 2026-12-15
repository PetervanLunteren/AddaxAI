"""Folder-run column policy for the shared export tables.

``tables_csv`` and ``tables_xlsx`` build their rows with the same
``export_crud`` builders that back the projects Export page, so the two
modes stay column-identical by default. A folder run has no sites and one
synthetic deployment, which leaves the site and deployment columns
carrying nothing.
This module trims them.

The trimming lives here, on the folder-run side, rather than in the
shared builders. Projects-mode exports therefore cannot regress by
construction: nothing in this file is reachable from them.

``deployment_id`` is dropped, and with it the rest of the site and
deployment part of the context block (``site_name``, ``latitude``,
``longitude``, ``site_tags``, ``deployment_start``, ``deployment_end``,
``deployment_tags``, ``trap_nights``). A folder run creates exactly one
queue entry, which becomes exactly one synthetic deployment (``rerun``
reuses it) with no site, so the id is the same UUID on every row and
points at a table the run never exports, and the other columns are
blank or repeat one value. That holds for the counts table too.

``notes`` is dropped. ``File.notes`` is writable over the API but no UI
ever sets it, so the column is always empty.

Everything else stays, the Summary's ``n_events`` and ``n_individuals``
included: a folder run writes the Counts table since its Counts step came
back (2026-09), so both columns count rows the user can open and check.

``sequence_id`` is kept, and so are ``sequence_start`` and ``sequence_end``: they
are the only columns that say which files belong to the same burst and
when it was, and ``sequence_id`` points at the rows of the counts table. A
key a user can group on is not a figure.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any

# Columns the shared builders emit that say nothing in a folder run.
OMITTED_COLUMNS = frozenset(
    {
        "site_name",
        "latitude",
        "longitude",
        "site_tags",
        "deployment_id",
        "deployment_start",
        "deployment_end",
        "deployment_tags",
        "trap_nights",
        "notes",
        # Distance estimation needs reference points per deployment, which
        # a folder run has no place for.
        "distance_m",
    }
)


def folder_run_table(
    headers: list[str],
    rows: Iterable[list[Any]],
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[list[str], Iterator[list[Any]]]:
    """Return `(headers, rows)` without `OMITTED_COLUMNS`.

    ``rows`` is mapped lazily, one row at a time, so a streamed table stays
    streamed. Input is not mutated. Tables that carry none of the omitted
    columns pass through unchanged.

    ``check_cancelled`` runs per row and raises to stop the export. Every
    table of a folder run passes here, so one check covers them all.
    """
    keep = [i for i, h in enumerate(headers) if h not in OMITTED_COLUMNS]

    def trimmed() -> Iterator[list[Any]]:
        for row in rows:
            if check_cancelled is not None:
                check_cancelled()
            yield [row[i] for i in keep]

    return [headers[i] for i in keep], trimmed()
