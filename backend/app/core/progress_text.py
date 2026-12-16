"""
Progress lines that the app can show in another language.

A worker writes its progress in English, for the log and for the command
line. The front end writes the same line in the user's language. For that it
has to know which line it is, so a `ProgressText` is the English text plus a
code and the values in it. It is a string, so everything that passes a
message along keeps working. A plain string, such as a raw line of a tool,
has no code and is shown as it is.

The texts per code are in `frontend/src/lib/progress-text.ts`.
`tests/test_progress_text.py` fails when the two sides differ.
"""

from typing import Any


class ProgressText(str):
    """An English progress line that also says which line it is."""

    code: str
    values: dict[str, Any]

    @property
    def step(self) -> dict[str, Any]:
        """The line as the front end reads it."""
        return {
            "code": self.code,
            "values": {name: step_of(v) or v for name, v in self.values.items()},
        }


def progress_text(code: str, text: str, **values: Any) -> ProgressText:
    """The line `text`, with `values` filled in at `{name}`. A value that is
    a progress line itself is translated too."""
    line = ProgressText(text.format(**values))
    line.code = code
    line.values = values
    return line


def step_of(message: Any) -> dict[str, Any] | None:
    """The code and values of a message, None when it is plain text."""
    return message.step if isinstance(message, ProgressText) else None


def step_text(message: str, number: int, total: int) -> ProgressText:
    """`message` with "Step 1/2 - " in front."""
    return progress_text(
        "step", "Step {number}/{total} - {message}", number=number, total=total, message=message
    )
