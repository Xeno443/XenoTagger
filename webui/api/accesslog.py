"""Logging of the API calls themselves (logger "app.api" - under "app",
already in core.logsetup.OUR_LOGGERS). The code they call (pipeline,
batch, review, tools) logs its own work; this only says who called what
and what came back.

  - INFO (logs/app.log, always): one line per call - method, route with
    its query, client address, status code and a short result (or the
    error detail): `API: POST /xtapi/v1/batch from 127.0.0.1 -> 202
    (6 images, mode missing)`. Refusals (401/403/409/429) too.
    Two exceptions keep the log readable: 429s are logged at most once
    per RATE_LOG_SECONDS with a count of the ones in between, and a
    polling GET (status, batch, downloads) whose short result is the same
    as last time is logged at DEBUG only - a script checking a batch
    every second would otherwise write thousands of identical lines.
  - DEBUG (Extended logging): the request body and query and the full
    response, with base64 image data replaced by its size and the API key
    masked. Headers aren't logged (they can carry the key).

AccessLog is plain ASGI middleware around the API's sub-app, so it also
sees what the guard refuses and routes that don't exist.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Callable
from urllib.parse import unquote

from core.config import SECRET_KEYS

log = logging.getLogger("app.api")

RATE_LOG_SECONDS = 10.0
POLLED = ("/v1/status", "/v1/batch", "/v1/downloads", "/v1/backends")  # GETs scripts call in a loop
_SECRET_KEYS = set(SECRET_KEYS) | {"api_key"}  # api_key: a key sent in a body by mistake
_IMAGE_KEYS = {"image_base64"}


def _size(n: int) -> str:
    return f"{n / (1024 * 1024):.1f} MB" if n >= 1024 * 1024 else f"{n / 1024:.0f} KB" if n >= 1024 else f"{n} B"


def sanitize(value: Any) -> Any:
    """A JSON value with base64 images replaced by their size and the API
    key masked - fit for the log."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k in _IMAGE_KEYS and isinstance(v, str):
                out[k] = f"<base64, {_size(len(v))}>"
            elif k in _SECRET_KEYS and isinstance(v, str):
                out[k] = "***" if v else ""
            else:
                out[k] = sanitize(v)
        return out
    if isinstance(value, list):
        return [sanitize(v) for v in value]
    return value


def _body_text(raw: bytes) -> str:
    if not raw:
        return "-"
    try:
        return json.dumps(sanitize(json.loads(raw)), ensure_ascii=False)
    except (ValueError, UnicodeDecodeError):
        return f"<{_size(len(raw))}, not JSON>"


def _detail(data: Any) -> str:
    detail = data.get("detail") if isinstance(data, dict) else None
    if isinstance(detail, list):  # FastAPI's validation errors
        detail = "; ".join(f"{'.'.join(str(p) for p in e.get('loc', [])[1:])}: {e.get('msg')}"
                           for e in detail if isinstance(e, dict))
    return str(detail) if detail else ""


# ------------------------------------------------------------------ short results

def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _status(d: dict) -> str:
    job = d.get("job")
    return f"pipeline {d['pipeline']['state']}" + (f", running: {job['label']}" if job else "")


def _pipeline(d: dict) -> str:
    return f"{'ok' if d.get('ok') else 'failed'}: {d.get('message', '')}"


def _caption(d: dict) -> str:
    text = f"{d['status']}, {', '.join(d.get('pieces', {})) or 'no pieces'}, {d.get('seconds', 0)}s"
    return text + (f" - {'; '.join(d['errors'])}" if d.get("errors") else "")


def _caption_file(d: dict) -> str:
    text = f"{d['status']}, {d.get('seconds', 0)}s"
    if d.get("new"):
        text += f", made {', '.join(d['new'])}"
    if d.get("reason"):
        text += f" ({d['reason']})"
    return text + (f" - {'; '.join(d['errors'])}" if d.get("errors") else "")


def _batch_start(d: dict) -> str:
    return f"{_plural(d['total'], 'image')}, mode {d['mode']}"


def _batch_get(d: dict) -> str:
    if d["state"] == "running":
        return f"running {d['processed']}/{d['total']}"
    return f"{d['state']}: {d.get('message', '')}"


def _settings_post(d: dict) -> str:
    text = f"changed {', '.join(d['changed'])}" if d.get("changed") else "nothing changed"
    if d.get("renamed_variants"):
        text += ", variants renamed " + ", ".join(f"{r['from']} -> {r['to']}" for r in d["renamed_variants"])
    if d.get("restart_pipeline_needed"):
        text += ", pipeline restart needed"
    return text


def _tools(d: dict) -> str:
    if d.get("applied"):
        return f"applied: {d.get('changed', 0)} changed"
    return f"dry run: {d.get('changed', 0)} to change"


def _review_scan(d: list) -> str:
    counts: dict[str, int] = {}
    for item in d:
        counts[item.get("status", "?")] = counts.get(item.get("status", "?"), 0) + 1
    return f"{_plural(len(d), 'image')}" + (": " + ", ".join(f"{n} {s}" for s, n in counts.items()) if counts else "")


def _downloads(d: dict) -> str:
    cur = d.get("current")
    return (f"downloading {cur['label']}" if cur else "idle") + (f", {len(d['queued'])} queued" if d.get("queued") else "")


_SUMMARIES: dict[tuple[str, str], Callable[[Any], str]] = {
    ("GET", "/v1/status"): _status,
    ("POST", "/v1/pipeline/start"): _pipeline,
    ("POST", "/v1/pipeline/stop"): _pipeline,
    ("POST", "/v1/pipeline/restart"): _pipeline,
    ("POST", "/v1/caption"): _caption,
    ("POST", "/v1/caption-file"): _caption_file,
    ("POST", "/v1/batch"): _batch_start,
    ("GET", "/v1/batch"): _batch_get,
    ("POST", "/v1/interrupt"): lambda d: d.get("result", ""),
    ("GET", "/v1/settings"): lambda d: f"{len(d)} settings",
    ("POST", "/v1/settings"): _settings_post,
    ("GET", "/v1/models"): lambda d: ", ".join(f"{b}: {len(v['rows'])} rows" for b, v in d.items()),
    ("POST", "/v1/models/active"): lambda d: d.get("message", ""),
    ("POST", "/v1/models/download"): lambda d: d.get("message", ""),
    ("GET", "/v1/downloads"): _downloads,
    ("GET", "/v1/backends"): lambda d: ", ".join(
        f"{k}: {'installing' if (v.get('install') or {}).get('running') else ('installed' if (v.get('install') or {}).get('installed') else 'not installed' if v.get('install') else '-')}"
        for k, v in d.items()),
    ("GET", "/v1/review/scan"): _review_scan,
    ("GET", "/v1/review/image"): lambda d: f"{d.get('kind')}, {d.get('status')}",
    ("POST", "/v1/review/image"): lambda d: d.get("message", ""),
    ("GET", "/v1/tools/scan"): lambda d: f"{_plural(d.get('images', 0), 'image')}, {len(d.get('broken', []))} broken, "
                                         f"{len(d.get('issues', []))} with issues",
}


def short_result(method: str, path: str, status: int, data: Any) -> str:
    """The INFO line's "(...)" part: the error detail, or the route's own
    summary of what it did."""
    if status >= 400:
        return _detail(data)
    fn = _SUMMARIES.get((method, path)) or (_tools if path.startswith("/v1/tools/") and method == "POST" else None)
    if fn is None and method == "POST" and path.startswith("/v1/backends/"):
        fn = lambda d: d.get("message", "")  # noqa: E731
    if fn is None:
        return ""
    try:
        return fn(data)
    except (KeyError, TypeError, AttributeError):
        return ""


# ------------------------------------------------------------------ middleware

class AccessLog:
    """ASGI middleware: logs each HTTP request to the app it wraps."""

    def __init__(self, app, prefix: str):
        self.app, self.prefix = app, prefix
        self._lock = threading.Lock()
        self._last_poll: dict[tuple[str, str], str] = {}  # (client, route) -> last short result
        self._refused_at = 0.0
        self._refused_quiet = 0  # 429s not logged since the last 429 line

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        start = time.monotonic()
        body = bytearray()
        out = bytearray()
        status = {"code": 500}
        started = {"yes": False}

        async def receive_logged():
            message = await receive()
            if message["type"] == "http.request":
                body.extend(message.get("body", b""))
            return message

        async def send_logged(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                started["yes"] = True
            elif message["type"] == "http.response.body":
                out.extend(message.get("body", b""))
            await send(message)

        try:
            await self.app(scope, receive_logged, send_logged)
        except Exception:
            # A bug in a route: the sub-app's handler has answered 500
            # already (api.server) - only the traceback is left to keep.
            log.exception("API: %s %s failed", scope.get("method"), scope.get("path"))
            if not started["yes"]:
                raise  # nothing was sent - let the server answer
        finally:
            try:
                self._log(scope, bytes(body), status["code"], bytes(out), time.monotonic() - start)
            except Exception:  # noqa: BLE001 - logging must never break a call
                log.exception("API: logging a call failed")

    def _log(self, scope, body: bytes, code: int, out: bytes, seconds: float) -> None:
        method, path = scope["method"], scope["path"]
        # Mounted: scope["path"] may or may not hold the prefix (Starlette
        # versions differ) - the route is what follows the prefix.
        route = path[len(self.prefix):] if path.startswith(self.prefix) else path
        query = unquote(scope.get("query_string", b"").decode("latin-1"))  # paths readable: C:\..., not C%5C...
        shown = f"{self.prefix}{route}" + (f"?{query}" if query else "")
        client = (scope.get("client") or ("?",))[0]
        try:
            data = json.loads(out) if out else None
        except ValueError:
            data = None
        result = short_result(method, route, code, data)
        line = f"API: {method} {shown} from {client} -> {code}" + (f" ({result})" if result else "")
        if log.isEnabledFor(logging.DEBUG):
            log.debug("API: %s %s %.2fs - request: %s - response: %s", method, shown, seconds,
                      _body_text(body), _body_text(out))

        if code == 429:
            with self._lock:
                now = time.monotonic()
                if now - self._refused_at < RATE_LOG_SECONDS:
                    self._refused_quiet += 1
                    return
                quiet, self._refused_quiet, self._refused_at = self._refused_quiet, 0, now
            log.info("%s%s", line, f" - and {quiet} more 429s in the last {RATE_LOG_SECONDS:.0f}s" if quiet else "")
            return
        if method == "GET" and route in POLLED and code == 200:
            with self._lock:
                key = (client, route)
                same = self._last_poll.get(key) == result
                self._last_poll[key] = result
            if same:
                return  # unchanged poll: only the DEBUG line above
        log.log(logging.WARNING if code >= 500 else logging.INFO, "%s", line)
