"""The route that serves the front end only serves the front end.

Tested on the function behind the route, because CI never builds
`frontend/dist` and the route does not exist without it.
"""

from pathlib import Path

import pytest

from app.main import _frontend_file


@pytest.fixture()
def dist(tmp_path: Path) -> Path:
    dist = tmp_path / "dist"
    (dist / "branding").mkdir(parents=True)
    (dist / "branding" / "logo.png").write_text("logo")
    (tmp_path / "secret.txt").write_text("secret")
    (tmp_path / "dist-other").mkdir()
    (tmp_path / "dist-other" / "secret.txt").write_text("secret")
    return dist


def test_a_front_end_file_is_served(dist: Path) -> None:
    assert _frontend_file(dist, "branding/logo.png") == dist / "branding" / "logo.png"


@pytest.mark.parametrize("path", ["", "projects/1/labels", "branding"])
def test_an_app_route_is_not_a_file(dist: Path, path: str) -> None:
    assert _frontend_file(dist, path) is None


def test_a_file_outside_the_front_end_is_not_served(dist: Path) -> None:
    secret = dist.parent / "secret.txt"
    assert secret.is_file()
    assert _frontend_file(dist, str(secret)) is None
    assert _frontend_file(dist, "../secret.txt") is None
    assert _frontend_file(dist, "branding/../../secret.txt") is None
    assert _frontend_file(dist, "../dist-other/secret.txt") is None
