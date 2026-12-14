"""Log levels and the settings lines written to the log - Gradio-free, so
the GUI (ui.tab_debuglog) and the CLI share them.

Two levels for our own code, set on our package loggers only (never the
root logger - every library's logger inherits from it, and Gradio's
httpx/asyncio chatter would flood the log):
  - normal (INFO): what ran with which parameters, per-image results,
    batch averages, warnings and errors.
  - extended (DEBUG, Settings -> Debug "Extended logging"): per-request
    detail on top - full prompts, token and context use, llama-server
    timings, what a thinking model reasoned before answering (or instead
    of answering), skip/reuse decisions, tagger output.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, fields

from .config import SECRET_KEYS, AppConfig

# Every top-level logger name our code logs under. "app" is a fixed name
# (app.py runs as __main__, the ui modules log as "app" too). A new
# top-level package needs adding here.
OUR_LOGGERS = ("core", "backends", "app", "cli")

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

# How much of one setting's value a settings line shows (characters) -
# prompts are long, extended logging writes them in full at pipeline start.
_VALUE_CHARS = 120


def set_extended(on: bool) -> None:
    """Applies immediately - no restart needed."""
    level = logging.DEBUG if on else logging.INFO
    for name in OUR_LOGGERS:
        logging.getLogger(name).setLevel(level)


def _short(value) -> str:
    text = repr(" ".join(value.split())) if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= _VALUE_CHARS else text[:_VALUE_CHARS] + "..."


def _shown(name: str, value) -> str:
    """A setting's value for the log - secrets (config.SECRET_KEYS, the API
    key) only as whether they're set."""
    if name in SECRET_KEYS:
        return "'***'" if value else "''"
    return _short(value)


def non_default_settings(cfg: AppConfig) -> str:
    """'key=value, ...' for every setting that differs from the built-in
    default - what this install actually changed."""
    defaults = asdict(AppConfig())
    current = asdict(cfg)
    parts = [f"{f.name}={_shown(f.name, current[f.name])}" for f in fields(AppConfig)
             if current[f.name] != defaults[f.name]]
    return ", ".join(parts) or "(all defaults)"


def changed_settings(old: AppConfig, new: AppConfig) -> str:
    """'key: old -> new, ...' for a Save."""
    a, b = asdict(old), asdict(new)
    return ", ".join(
        f"{f.name}: {_shown(f.name, a[f.name])} -> {_shown(f.name, b[f.name])}"
        for f in fields(AppConfig) if a[f.name] != b[f.name]
    )
