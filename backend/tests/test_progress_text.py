"""Progress lines carry a code, and the front end knows every code."""

import ast
import json
import re
from pathlib import Path

from app.core.progress_text import progress_text, step_of, step_text

REPO = Path(__file__).resolve().parents[2]


def _lines_in_the_backend() -> dict[str, set[str]]:
    """Every code with its English text, from the calls in the code."""
    lines: dict[str, set[str]] = {}
    for path in (REPO / "backend" / "app").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            if getattr(node.func, "id", None) != "progress_text":
                continue
            code, text = (arg.value for arg in node.args[:2])  # literals, or this fails
            lines.setdefault(code, set()).add(re.sub(r"\{(\w+)(:[^}]*)?\}", r"{{\1}}", text))
    return lines


def test_the_front_end_has_the_same_text_for_every_code():
    source = (REPO / "frontend" / "src" / "lib" / "progress-text.ts").read_text(encoding="utf-8")
    pattern = r'"([\w.]+)": \((?:values)?\) =>\s*t\(\s*"[\w.]+",\s*"([^"]*)"'
    front_end = {code: {text} for code, text in re.findall(pattern, source)}
    assert front_end == _lines_in_the_backend()


def test_a_line_is_its_english_text():
    line = progress_text("x.y", "{done:,} of {total}", done=1234, total=5000)
    assert line == "1,234 of 5000"
    assert json.dumps(line) == '"1,234 of 5000"'
    assert step_of(line) == {"code": "x.y", "values": {"done": 1234, "total": 5000}}


def test_plain_text_has_no_code():
    assert step_of("numpy-2.1.0") is None


def test_a_line_inside_a_line_keeps_its_code():
    inner = progress_text("x.y", "Downloading")
    line = step_text(inner, 1, 2)
    assert line == "Step 1/2 - Downloading"
    assert step_of(line)["values"]["message"] == {"code": "x.y", "values": {}}
    assert step_of(step_text("raw line", 1, 2))["values"]["message"] == "raw line"
