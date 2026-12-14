"""The API's FastAPI sub-app and its guard.

mount(app, cfg) is called by app.main after Gradio's launch, with the
FastAPI app Gradio runs: the routes (api.routes) go into their own
FastAPI app mounted at /xtapi, so /xtapi/docs and /xtapi/openapi.json list
only them. Errors are FastAPI's usual {"detail": "..."} with a status code
(400 bad request, 401 key, 403 origin/host, 404 not found, 409 busy or
wrong pipeline state, 413 body too big, 429 too many requests).

guard() runs before every route:
  - Host must be this machine (localhost/127.0.0.1/[::1]) - a page on a
    domain that resolves to 127.0.0.1 (DNS rebinding) gets nothing.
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

from api.accesslog import AccessLog
from core import apikey
from core import config as config_mod
from ui import state

log = logging.getLogger("app.api")

PREFIX = "/xtapi"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}
RATE_BURST = 30
RATE_PER_SECOND = 10.0
MAX_BODY_BYTES = 64 * 1024 * 1024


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


def guard(request: Request) -> None:
    if _host_name(request.headers.get("host", "")) not in LOCAL_HOSTS:
        raise HTTPException(403, "The API only answers requests to localhost/127.0.0.1.")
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
    return AccessLog(sub, PREFIX)  # every call logged (api.accesslog)


def mount(app: FastAPI, cfg: config_mod.AppConfig, port: int) -> None:
    app.mount(PREFIX, build())
    log.info("API enabled: http://127.0.0.1:%d%s/v1 (reference: http://127.0.0.1:%d%s/docs)%s",
             port, PREFIX, port, PREFIX, ", key required" if cfg.api_key_hash else "")
