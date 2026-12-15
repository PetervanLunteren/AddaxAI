"""Refuse requests that do not come from the app on this machine.

The backend listens on 127.0.0.1, which keeps other machines out but not
the user's own browser: any web page open there can send it requests.
CORS does not stop that. It only keeps the page from reading the answer.
"""

import re

from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.core.logging_config import get_logger

logger = get_logger(__name__)

# Any port, because the backend and the Vite dev server can both be moved.
_LOCAL = r"(localhost|127\.0\.0\.1)(:\d+)?"
_LOCAL_HOST = re.compile(_LOCAL, re.IGNORECASE)
_LOCAL_ORIGIN = re.compile(rf"https?://{_LOCAL}", re.IGNORECASE)


class LocalOnlyMiddleware:
    """
    Let a request through only when its Host, and its Origin if it has
    one, name this machine.

    Host stops DNS rebinding, where a foreign name points at 127.0.0.1.
    Origin stops every other page: browsers send it with each WebSocket
    and each request that changes something. Electron's main process and
    scripts send none, so a missing Origin passes.

    A plain ASGI class, because `@app.middleware("http")` never sees a
    WebSocket.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        host = headers.get("host", "")
        origin = headers.get("origin")
        if _LOCAL_HOST.fullmatch(host) and (
            origin is None or _LOCAL_ORIGIN.fullmatch(origin)
        ):
            await self.app(scope, receive, send)
            return

        logger.warning(
            f"Refused a request from outside the app: {scope['path']!r} "
            f"(host {host!r}, origin {origin!r})"
        )
        if scope["type"] == "websocket":
            # Closing before accepting makes the server answer 403.
            await send({"type": "websocket.close", "code": 1008})
        else:
            await PlainTextResponse("Forbidden", 403)(scope, receive, send)
