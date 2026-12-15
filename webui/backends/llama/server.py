"""llama-server process lifecycle.

Two modes, chosen via AppConfig.server_mode:
  - "managed": if something already answers at MANAGED_HOST:server_port,
    use it and never touch it. Otherwise start llama-server.exe ourselves
    (always bound to MANAGED_HOST - a subprocess this app spawns and talks
    to itself has no reason to bind anywhere else) and stop it again when
    we're done.
  - "external": never manage a process, always talk to external_url
    (which may point at another machine entirely) - this app has no
    business touching anything there, ever.

Interrupting a caption doesn't need the process killed: the client
streams, and llama-server cancels a streaming request within
milliseconds of the connection closing (tested 2026-10-18 - a
non-streaming request did run to the end). Stopping the pipeline (which
stops this process) is only Interrupt's fallback - see ui/operation.py.

Only ever manages a process we ourselves started (resolve_server returns
managed_server=None whenever the server was already running, in either
mode) - this module will never kill something it didn't launch, on this
machine or, in external mode, especially not one that may be running on
a completely different machine.

(An earlier version of this module tracked spawned PIDs on disk to
recognize and re-adopt an orphaned llama-server.exe across app restarts -
removed after concluding the real-world trigger for that orphaning was
too narrow to justify the added complexity: closing the app's console
window already reliably kills everything attached to it, including
llama-server.exe, so the only case that actually left an orphan behind
was something surgically killing just the Python process without
touching the window - not normal usage.)
"""

from __future__ import annotations

import logging
import shlex
import subprocess
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import requests

from core.config import ROOT_DIR, WEBUI_DIR, AppConfig

LLAMA_SERVER_EXE = ROOT_DIR / "llama" / "llama-server.exe"
LOG_PATH = WEBUI_DIR / "logs" / "llama-server.log"

# Managed mode always binds/talks to localhost - it's a subprocess this
# app itself spawns and is the only intended client of, so there's no
# real use case for a user-configurable host there (unlike external mode,
# which legitimately may point at a different machine).
MANAGED_HOST = "127.0.0.1"

log = logging.getLogger(__name__)


class ServerError(RuntimeError):
    pass


LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
# A server on this PC accepts at once; a closed local port on Windows only
# fails after the whole timeout (it retries the refused connection) - the
# status bar and every Settings save asked this while llama was stopped.
LOCAL_CONNECT_TIMEOUT = 0.25


def is_healthy(base_url: str, timeout: float = 1.5) -> bool:
    connect = LOCAL_CONNECT_TIMEOUT if urlparse(base_url).hostname in LOCAL_HOSTS else timeout
    try:
        resp = requests.get(f"{base_url}/health", timeout=(connect, timeout))
        return resp.status_code == 200
    except requests.RequestException:
        return False


def get_loaded_model_name(base_url: str, timeout: float = 1.5) -> Optional[str]:
    """Asks the server what model it actually has loaded, via /props.
    Useful when we didn't start the server ourselves (external mode, or
    someone else's already-running server) and so don't otherwise know.
    """
    try:
        resp = requests.get(f"{base_url}/props", timeout=timeout)
        if resp.status_code != 200:
            log.debug("/props at %s returned HTTP %s", base_url, resp.status_code)
            return None
        model_path = resp.json().get("model_path")
        return Path(model_path).name if model_path else None
    except requests.RequestException as exc:
        log.debug("/props at %s unreachable: %s", base_url, exc)
        return None


# base_url -> the /props answer read by log_server_info() (the client's
# context-use lines need n_ctx).
_props: dict[str, dict] = {}

# Words in a chat template that mean the model can reason before it
# answers (llama-server then sends that reasoning as reasoning_content).
_THINKING_MARKERS = ("enable_thinking", "<think>", "reasoning_content", "thinking")


def log_server_info(base_url: str) -> None:
    """Reads /props once (after a start, or on first use of an external
    server) and logs what matters for captioning: the model, the context a
    request gets (n_ctx, per slot - --parallel 1 means all of it), vision
    support and whether the chat template can think."""
    try:
        resp = requests.get(f"{base_url}/props", timeout=3)
        props = resp.json() if resp.status_code == 200 else {}
    except (requests.RequestException, ValueError) as exc:
        log.info("llama-server at %s: /props unavailable (%s)", base_url, exc)
        return
    _props[base_url] = props
    gen = props.get("default_generation_settings") or {}
    template = props.get("chat_template") or ""
    thinks = any(marker in template.lower() for marker in _THINKING_MARKERS)
    log.info(
        "llama-server at %s: model %s, context %s tokens per request, vision %s, build %s, "
        "chat template %s",
        base_url, Path(props.get("model_path") or "?").name, gen.get("n_ctx", "?"),
        (props.get("modalities") or {}).get("vision", "?"), props.get("build_info", "?"),
        "mentions thinking (the model may reason before answering - that uses tokens too)" if thinks
        else "shows no sign of thinking",
    )
    log.debug("llama-server chat_template_caps: %s", props.get("chat_template_caps"))
    log.debug("llama-server default generation settings: %s", gen.get("params", gen))
    log.debug("llama-server chat template (%d chars):\n%s", len(template), template)


def context_size(base_url: str) -> Optional[int]:
    """n_ctx from the last log_server_info() of this server, if known."""
    return ((_props.get(base_url) or {}).get("default_generation_settings") or {}).get("n_ctx")


class ManagedServer:
    """A llama-server process we started and are responsible for stopping."""

    def __init__(self, base_url: str, process: subprocess.Popen):
        self.base_url = base_url
        self.process = process

    def stop(self) -> None:
        if self.process.poll() is not None:
            log.debug("Managed llama-server (pid %s) already exited", self.process.pid)
            return
        log.info("Stopping managed llama-server (pid %s)", self.process.pid)
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            log.warning("llama-server (pid %s) didn't terminate gracefully - killing it", self.process.pid)
            self.process.kill()
            self.process.wait(timeout=10)


def _start_process(cfg: AppConfig, model_path: Path, mmproj_path: Path) -> subprocess.Popen:
    if not LLAMA_SERVER_EXE.exists():
        raise ServerError(
            f"llama-server.exe not found at {LLAMA_SERVER_EXE}. "
            f"Install it from Settings -> Llama in the GUI, or run "
            f"`cli.cmd --install-llama <backend>` (see --help)."
        )

    argv = [
        str(LLAMA_SERVER_EXE),
        "-m", str(model_path),
        "--mmproj", str(mmproj_path),
        "--host", MANAGED_HOST,
        "--port", str(cfg.server_port),
        "-ngl", str(cfg.n_gpu_layers),
        "-c", str(cfg.context_size),
        "--parallel", "1",
    ]
    if cfg.extra_server_args.strip():
        argv.extend(shlex.split(cfg.extra_server_args))

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(LOG_PATH, "w", encoding="utf-8")
    log.info("Starting llama-server: %s", " ".join(argv))
    return subprocess.Popen(
        argv, stdout=log_file, stderr=subprocess.STDOUT, cwd=str(LLAMA_SERVER_EXE.parent)
    )


def resolve_server(
    cfg: AppConfig,
    model_path: Optional[Path],
    mmproj_path: Optional[Path],
    ready_timeout: float = 120.0,
) -> tuple[str, Optional[ManagedServer]]:
    """Returns (base_url, managed_server). managed_server is None if we
    should not stop it (either it was already running, or mode is external).
    """
    if cfg.server_mode == "external":
        base_url = cfg.external_url.rstrip("/")
        if not is_healthy(base_url):
            log.warning("External server mode but nothing answering at %s", base_url)
            raise ServerError(f"No server responding at {base_url}")
        log.debug("Using external server at %s", base_url)
        return base_url, None

    base_url = f"http://{MANAGED_HOST}:{cfg.server_port}"
    if is_healthy(base_url):
        log.info("Reusing already-running server at %s", base_url)
        return base_url, None

    if model_path is None or mmproj_path is None:
        log.warning("resolve_server: no valid model/mmproj to start llama-server with")
        raise ServerError("No valid model/mmproj selected to start llama-server with.")

    wait_start = time.monotonic()
    process = _start_process(cfg, model_path, mmproj_path)
    deadline = wait_start + ready_timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            log.warning("llama-server (pid %s) exited early with code %s", process.pid, process.returncode)
            raise ServerError(
                f"llama-server exited early (code {process.returncode}); "
                f"see {LOG_PATH}"
            )
        if is_healthy(base_url):
            log.info("llama-server ready after %.1fs (pid %s)", time.monotonic() - wait_start, process.pid)
            return base_url, ManagedServer(base_url, process)
        time.sleep(0.5)

    log.warning("llama-server (pid %s) did not become ready within %.0fs - killing it", process.pid, ready_timeout)
    process.terminate()
    raise ServerError(f"llama-server did not become ready within {ready_timeout}s")

