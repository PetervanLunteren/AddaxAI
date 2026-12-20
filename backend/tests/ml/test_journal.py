"""The results journal an interrupted step continues from (journal.py).

The rules: the first line holds the settings and the app starts the
journal over when they change; reading stops at the first line that is
not whole, and appending starts there, so a crash mid-line costs that
one result and nothing after it.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from app.ml.inference import journal

SETTINGS = {"detection_model_id": "MD5A-0-0", "image_size": None, "fps": 3.0}


def _journal(tmp_path: Path, results: list[dict]) -> Path:
    path = tmp_path / "step.jsonl"
    journal.prepare(path, SETTINGS)
    _, writer = journal.resume(path)
    with writer:
        for result in results:
            writer.write(result)
    return path


def test_results_written_are_read_back_in_order(tmp_path):
    path = _journal(tmp_path, [{"file": "a.mp4"}, {"file": "b.mp4"}])

    results, writer = journal.resume(path)
    writer.close()

    assert results == [{"file": "a.mp4"}, {"file": "b.mp4"}]
    assert journal.count(path, SETTINGS) == 2


def test_the_same_settings_keep_the_results(tmp_path):
    path = _journal(tmp_path, [{"file": "a.mp4"}])

    assert journal.prepare(path, SETTINGS) == 1
    assert journal.prepare(path, dict(SETTINGS)) == 1


def test_other_settings_start_the_journal_over(tmp_path):
    path = _journal(tmp_path, [{"file": "a.mp4"}])

    other = {**SETTINGS, "fps": 1.0}
    assert journal.count(path, other) == 0
    assert journal.prepare(path, other) == 0

    results, writer = journal.resume(path)
    writer.close()
    assert results == []
    assert journal.count(path, SETTINGS) == 0


def test_a_missing_or_unreadable_journal_counts_as_none(tmp_path):
    assert journal.count(tmp_path / "missing.jsonl", SETTINGS) == 0

    broken = tmp_path / "broken.jsonl"
    broken.write_text('{"settin')
    assert journal.count(broken, SETTINGS) == 0
    assert journal.prepare(broken, SETTINGS) == 0
    assert journal.count(broken, SETTINGS) == 0


def test_a_line_cut_off_by_a_crash_is_dropped_and_appending_starts_there(tmp_path):
    """A crash mid-write leaves half a line. Without the cut, the next
    line would be glued onto it and both would be lost."""
    path = _journal(tmp_path, [{"file": "a.mp4"}])
    with open(path, "a") as f:
        f.write('{"file": "b.m')

    results, writer = journal.resume(path)
    assert results == [{"file": "a.mp4"}]
    with writer:
        writer.write({"file": "c.mp4"})

    results, writer = journal.resume(path)
    writer.close()
    assert results == [{"file": "a.mp4"}, {"file": "c.mp4"}]


def test_reading_stops_at_the_first_line_that_does_not_parse(tmp_path):
    """One rule for a broken line, wherever it is: what follows it is
    done again, never trusted."""
    path = _journal(tmp_path, [{"file": "a.mp4"}])
    with open(path, "a") as f:
        f.write("not json\n")
        f.write(json.dumps({"file": "b.mp4"}) + "\n")

    results, writer = journal.resume(path)
    writer.close()

    assert results == [{"file": "a.mp4"}]
    assert path.read_text().splitlines()[1:] == ['{"file": "a.mp4"}']


def test_every_line_reaches_the_file_before_the_writer_closes(tmp_path):
    """A step that dies keeps every result it wrote, not only the ones
    up to the last sync."""
    path = tmp_path / "step.jsonl"
    journal.prepare(path, SETTINGS)
    _, writer = journal.resume(path)
    writer.write({"file": "a.mp4"})

    assert journal.count(path, SETTINGS) == 1
    writer.close()


def test_the_helper_runs_on_python_3_8():
    """The classification worker loads it in the tensorflow-v1 env, which
    is Python 3.8."""
    source = Path(journal.__file__).read_text()
    ast.parse(source, feature_version=(3, 8))
