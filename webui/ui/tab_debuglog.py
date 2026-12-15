"""Debuglog tab (opt-in via Settings -> Debug) and the GUI's log setup:
logs/app.log is always written, the in-memory buffer behind the tab only
when the tab is on. Levels: core.logsetup (normal, or extended via
Settings -> Debug)."""

from __future__ import annotations

import logging
import os
from collections import deque

import gradio as gr

from backends.llama.server import LOG_PATH
from backends.llama.session import has_managed_process
from core import config as config_mod
from core import logsetup
from ui import state
from ui.context import BuildContext

log = logging.getLogger("app")  # fixed name, see app.py

# Our own code's log output (core.*/backends.*/app all log via the
# standard `logging` module) goes to a plain text file - readable after
# the fact, by the user or a coding assistant working on this repo - and,
# with the Debuglog tab on, to a bounded buffer the tab's textbox polls.
_PY_LOG_BUFFER: deque[str] = deque(maxlen=2000)
PY_LOG_PATH = config_mod.WEBUI_DIR / "logs" / "app.log"
# The run before this one - app.log starts fresh on every launch, and a
# crash followed by a relaunch shouldn't lose what led up to it.
PREVIOUS_LOG_PATH = PY_LOG_PATH.with_name("app.previous.log")


class _BufferLogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        _PY_LOG_BUFFER.append(self.format(record))


def setup_logging() -> None:
    """Attaches the file handler (and the buffer, if debug_tab_enabled)
    and sets the levels - called once from app.py's main(), deliberately
    NOT at module import time: scratch test scripts `import app` too, and
    a mode="w" FileHandler attached at import truncated the running app's
    log out from under it. Scoping this to the real entrypoint keeps a
    plain `import app` side-effect-free on disk."""
    formatter = logging.Formatter(logsetup.LOG_FORMAT)
    root = logging.getLogger()

    if state.current_cfg.debug_tab_enabled:
        buffer_handler = _BufferLogHandler()
        buffer_handler.setFormatter(formatter)
        root.addHandler(buffer_handler)

    # Fresh on every app start, like llama-server.log (the previous run is
    # kept as app.previous.log).
    PY_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        if PY_LOG_PATH.exists():
            os.replace(PY_LOG_PATH, PREVIOUS_LOG_PATH)
    except OSError:
        pass  # opened elsewhere - started over below
    try:
        PY_LOG_PATH.write_text("", encoding="utf-8")
    except OSError:
        pass
    # mode="a", not "w": demo.launch() runs uvicorn's logging.config.dictConfig,
    # which closes every existing handler. A closed FileHandler reopens on
    # the next record - except in mode "w", where it silently drops
    # everything from then on (CPython issue #42378).
    file_handler = logging.FileHandler(PY_LOG_PATH, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    logsetup.set_extended(state.current_cfg.debug_extended_logging)
    logsetup.quiet_windows_disconnects()


def get_python_debug_text() -> str:
    # Newest first - the boxes don't reliably autoscroll on periodic
    # Timer.tick updates (Gradio's autoscroll is gated on streaming/
    # generating state, not plain polled value replacement), so the latest
    # line needs to be visible without scrolling.
    return "\n".join(reversed(_PY_LOG_BUFFER)) or "(no log output yet)"


def get_llama_debug_text() -> str:
    if not has_managed_process():
        return "n/a"
    try:
        text = LOG_PATH.read_text(encoding="utf-8", errors="replace")
        return "\n".join(reversed(text.splitlines())) if text else "(empty)"
    except OSError as exc:
        return f"(could not read {LOG_PATH}: {exc})"


def clear_debug_ui() -> tuple[str, str]:
    _PY_LOG_BUFFER.clear()
    try:
        PY_LOG_PATH.write_text("", encoding="utf-8")
    except OSError:
        pass
    if has_managed_process():
        try:
            LOG_PATH.write_text("", encoding="utf-8")
        except OSError:
            pass
    return get_python_debug_text(), get_llama_debug_text()


def build(ctx: BuildContext):
    cfg = state.current_cfg
    with gr.Tab("Debuglog", visible=cfg.debug_tab_enabled):
        gr.Markdown(f"**App log** (also written to `{PY_LOG_PATH}`)")
        debug_python_box = gr.Textbox(
            lines=18, max_lines=18, interactive=False, show_label=False,
            value=get_python_debug_text(),
        )
        gr.Markdown("**llama-server output** (n/a unless started by this app)")
        debug_llama_box = gr.Textbox(
            lines=18, max_lines=18, interactive=False, show_label=False,
            value=get_llama_debug_text(),
        )
        debug_clear_btn = gr.Button("Clear")
        debug_clear_btn.click(clear_debug_ui, [], [debug_python_box, debug_llama_box])

    if cfg.debug_tab_enabled:
        ctx.on_tick(get_python_debug_text, [], [debug_python_box])
        ctx.on_tick(get_llama_debug_text, [], [debug_llama_box])
