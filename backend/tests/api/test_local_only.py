"""The backend answers the app on this machine, and no other web page.

It listens on 127.0.0.1, but the user's browser runs there too, so any
page they have open can send it requests. CORS only hides the answer
from such a page. These tests pin the guard that refuses the request.

A refused reset is the probe: with a wrong confirmation word the route
answers 400 and deletes nothing, so 400 means "reached the route".
"""

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.main import create_app

# In full, because the test client ignores its base_url for a WebSocket.
WS_URL = "ws://localhost:8000/ws/jobs/x"


@pytest.fixture()
def local_client() -> TestClient:
    return TestClient(create_app(), base_url="http://localhost:8000")


def _reset(client: TestClient, headers: dict[str, str]) -> int:
    body = b'{"confirmation": "wrong word"}'
    return client.post("/api/setup/reset", content=body, headers=headers).status_code


@pytest.mark.parametrize(
    "origin",
    [
        "https://evil.example",
        "http://localhost.evil.example:8000",
        "http://evil.example/localhost:8000",
        "http://localhost:8000@evil.example",
        "null",  # a sandboxed frame or a local HTML file
    ],
)
def test_a_foreign_origin_is_refused(local_client: TestClient, origin: str) -> None:
    assert _reset(local_client, {"Origin": origin}) == 403


@pytest.mark.parametrize(
    "host", ["evil.example:8000", "localhost.evil.example", "127.0.0.1.evil.example"]
)
def test_a_foreign_host_is_refused(local_client: TestClient, host: str) -> None:
    """DNS rebinding: a foreign name that points at 127.0.0.1."""
    assert local_client.get("/health", headers={"Host": host}).status_code == 403


@pytest.mark.parametrize(
    "headers", [{"Origin": "https://evil.example"}, {"Host": "evil.example:8000"}]
)
def test_a_foreign_websocket_is_refused(
    local_client: TestClient, headers: dict[str, str]
) -> None:
    with (
        pytest.raises(WebSocketDisconnect),
        local_client.websocket_connect(WS_URL, headers=headers),
    ):
        pass


@pytest.mark.parametrize(
    "headers",
    [
        {},  # Electron's main process and scripts send no Origin
        {"Origin": "http://localhost:8000"},
        {"Origin": "http://127.0.0.1:8000", "Host": "127.0.0.1:8000"},
        {"Origin": "http://localhost:5199"},  # dev server on a port of its own
    ],
)
def test_the_app_itself_passes(
    local_client: TestClient, headers: dict[str, str]
) -> None:
    assert _reset(local_client, headers) == 400
    with local_client.websocket_connect(WS_URL, headers=headers):
        pass
