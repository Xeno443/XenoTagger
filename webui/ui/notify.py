"""notify() - the one place a Gradio popup toast gets fired.

notify() needs a Gradio callback. Code that may run anywhere else (API
routes and the API batch thread, app.main at launch, and
pipeline_status.refresh(), which both callbacks and the API call) uses
notify_later(): it logs at once and queues the toast; the frame's 2s
tick pops the queue with flush_pending(). With several pages open, the
first page's tick gets the toast (the same as a crash toast always was)."""

from __future__ import annotations

import logging
import threading
from collections import deque

import gradio as gr

log = logging.getLogger("app")  # fixed name, see app.py

# gr.Error is deliberately not in here, even though it's the "error"-
# flavored popup - unlike gr.Info/gr.Warning (plain calls that post a
# toast and let execution continue), gr.Error only displays anything
# when *raised* and allowed to propagate all the way out to Gradio's own
# dispatcher, which aborts whatever function raised it. That's the wrong
# shape for notify's callers below - none of them want firing a popup
# to also cut their own function off before it returns its normal
# outputs. So "error" still logs as a real log.error() line, it just
# surfaces as a (non-fatal) warning-styled toast rather than a red one.
_POPUP_FNS = {"info": gr.Info, "warning": gr.Warning, "error": gr.Warning}


def notify(text: str, level: str = "info") -> None:
    """The one place a Gradio popup toast gets fired - replaces what used
    to be scattered direct gr.Info/gr.Warning calls. level picks both the
    log.<level>() call (written to logs/app.log - see ui.tab_debuglog's
    setup_logging) and the matching popup type - see
    _POPUP_FNS above for why "error" still pops a warning-styled toast,
    not a red one. This always pops a toast - for a message that should
    only be logged, call log.<level>() directly instead.

    Must be called from inside a real Gradio callback (click/tick/load
    handler) - like gr.Info/Warning themselves, it needs Gradio's request
    context, so it can't be called from a raw background thread (e.g. the
    batch/download/install worker threads) - use notify_later() there."""
    getattr(log, level)(text)
    _POPUP_FNS[level](text)


# Bounded so toasts queued while no page is open can't pile up forever.
_pending: deque[tuple[str, str]] = deque(maxlen=20)
_pending_lock = threading.Lock()


def notify_later(text: str, level: str = "info") -> None:
    """notify() for any thread: logs now, toasts on the next 2s tick."""
    getattr(log, level)(text)
    with _pending_lock:
        _pending.append((text, level))


def flush_pending() -> None:
    """The 2s tick's handler: shows the toasts notify_later() queued."""
    with _pending_lock:
        items = list(_pending)
        _pending.clear()
    for text, level in items:
        _POPUP_FNS[level](text)
