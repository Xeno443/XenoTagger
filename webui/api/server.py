"""The API's FastAPI sub-app and its guard.

mount(app, cfg) is called by app.main after Gradio's launch, with the
FastAPI app Gradio runs: the routes (api.routes) go into their own
FastAPI app mounted at /xtapi, so /xtapi/docs and /xtapi/openapi.json list
only them. Errors are FastAPI's usual {"detail": "..."} with a status code
(400 bad request, 401 key, 403 origin/host, 404 not found, 409 busy or
wrong pipeline state, 413 body too big, 429 too many requests). An
unexpected error (a bug) answers 500 {"detail": UNEXPECTED}; its
traceback goes to app.log (api.accesslog).

Network access (cfg.api_listen/api_https, decided once by app.main at
launch - mount() gets the outcome): listening, the API answers other
machines too, but only while a key is set (a key removed while running
locks them out again). The web page itself stays on this PC: LocalOnlyUI,
put in front of Gradio's app, answers other machines' requests for
anything outside /xtapi with 403.

guard() runs before every route:
  - Host must be this machine (localhost/127.0.0.1/[::1]) - a page on a
    domain that resolves to 127.0.0.1 (DNS rebinding) gets nothing. Not
    while listening: other machines use this PC's name or address (any
    name - Tailscale and the like); the Origin check and the key still
    apply.
  - A request carrying an Origin header must come from a page on this
    machine: browsers add Origin to cross-site requests, so a web page open
    in the browser can't send commands. Scripts send no Origin.
  - Rate limit: a token bucket over all callers (RATE_BURST requests at
    once, RATE_PER_SECOND after that) - 429 beyond it. Polling progress
    once a second is far below it. Before the key check, so it also caps
    how many keys can be tried (each wrong one costs ~0.1s to hash).
  - The key, when cfg.api_key_hash is set (read per request - a new key
    applies on Save): "Authorization: Bearer <key>" or "X-API-Key",
    checked against the hash (core.apikey).
  - Body size: MAX_BODY_BYTES (a base64 image is ~1.4x the file).
"""

from __future__ import annotations

import logging
import threading
import time
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.middleware import Middleware

from api.accesslog import AccessLog
from core import apikey, tls
from core import config as config_mod
from ui import state

log = logging.getLogger("app.api")

PREFIX = "/xtapi"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}
RATE_BURST = 30
RATE_PER_SECOND = 10.0
MAX_BODY_BYTES = 64 * 1024 * 1024
UNEXPECTED = "Unexpected error - see app.log."


class _Bucket:
    def __init__(self, burst: int, per_second: float):
        self.burst, self.per_second = burst, per_second
        self.tokens = float(burst)
        self.at = time.monotonic()
        self.lock = threading.Lock()

    def take(self) -> bool:
        with self.lock:
            now = time.monotonic()
            self.tokens = min(self.burst, self.tokens + (now - self.at) * self.per_second)
            self.at = now
            if self.tokens < 1:
                return False
            self.tokens -= 1
            return True


_bucket = _Bucket(RATE_BURST, RATE_PER_SECOND)
_keys = apikey.KeyChecker()


def _host_name(host: str) -> str:
    """'127.0.0.1:7901' -> '127.0.0.1', '[::1]:7901' -> '[::1]'."""
    host = host.strip().lower()
    if host.startswith("["):
        return host[: host.find("]") + 1]
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


_listening = False  # set by mount() - the API answers other machines


def _local_clients() -> set[str]:
    return {"127.0.0.1", "::1", *tls.local_names()[1]}


def guard(request: Request) -> None:
    if not _listening and _host_name(request.headers.get("host", "")) not in LOCAL_HOSTS:
        raise HTTPException(403, "The API only answers requests to localhost/127.0.0.1.")
    if _listening and not state.current_cfg.api_key_hash and request.client is not None \
            and request.client.host not in _local_clients():
        raise HTTPException(403, "Other machines can only use the API while a key is set (Settings -> API).")
    origin = request.headers.get("origin")
    if origin is not None and (urlsplit(origin).hostname or "").lower() not in LOCAL_HOSTS - {"[::1]"}:
        log.warning("API: refused a request from the web page origin %s", origin)
        raise HTTPException(403, "Requests from web pages on other sites are refused.")
    if not _bucket.take():
        raise HTTPException(429, "Too many requests - slow down.")
    if stored := state.current_cfg.api_key_hash:
        auth = request.headers.get("authorization", "")
        given = auth[7:].strip() if auth.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
        if not given or not _keys.check(given, stored):
            raise HTTPException(401, "Missing or wrong API key (Settings -> API).")
    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > MAX_BODY_BYTES:
        raise HTTPException(413, f"Request body over {MAX_BODY_BYTES // (1024 * 1024)} MB.")


def build() -> FastAPI:
    """The sub-app with every route (tests call this directly)."""
    from api import routes  # here, not at the top: routes imports the ui modules

    sub = FastAPI(
        title="XenoTagger API", version=config_mod.APP_VERSION,
        description="Remote control for XenoTagger - see readme/api.md.",
        dependencies=[Depends(guard)],
    )
    sub.include_router(routes.router)

    @sub.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        # Starlette sends this answer, then re-raises - AccessLog logs the traceback.
        return JSONResponse({"detail": UNEXPECTED}, status_code=500)

    return AccessLog(sub, PREFIX)  # every call logged (api.accesslog)


class LocalOnlyUI:
    """ASGI middleware for Gradio's whole app while listening: other
    machines get the API ("/xtapi") and nothing else - the web page has
    no login, so it stays on this PC."""

    def __init__(self, app):
        self.app = app
        self.local = _local_clients()

    async def __call__(self, scope, receive, send):
        client = (scope.get("client") or ("",))[0]
        if scope["type"] in ("http", "websocket") and client not in self.local \
                and not scope.get("path", "").startswith(PREFIX):
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
                return
            body = ("The XenoTagger web page is only available on the PC it runs on. "
                    f"Other machines can use the API: {PREFIX}/v1/...").encode()
            await send({"type": "http.response.start", "status": 403,
                        "headers": [(b"content-type", b"text/plain; charset=utf-8")]})
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send)


def urls(port: int, listen: bool, https: bool) -> list[str]:
    """The addresses the API answers at, this PC's first."""
    scheme = "https" if https else "http"
    hosts = ["127.0.0.1"]
    if listen:
        names, ips = tls.local_names()
        hosts += [h for h in names[1:] + ips if h not in hosts]
    return [f"{scheme}://{h}:{port}{PREFIX}/v1" for h in hosts]


def mount(app: FastAPI, cfg: config_mod.AppConfig, port: int, listen: bool = False, https: bool = False) -> None:
    global _listening
    _listening = listen
    app.mount(PREFIX, build())
    if listen:
        # Starlette refuses add_middleware once serving - put it in front
        # and rebuild the stack (as Forge does for its own middleware).
        app.user_middleware.insert(0, Middleware(LocalOnlyUI))
        if app.middleware_stack is not None:
            app.middleware_stack = app.build_middleware_stack()
    where = urls(port, listen, https)
    log.info("API enabled: %s (reference: %s)%s%s", where[0], where[0][:-3] + "/docs",
             ", key required" if cfg.api_key_hash else "",
             f", listening on the network: {', '.join(where[1:])}" if listen else "")
