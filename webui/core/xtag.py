"""The caption json - one wolf.xtag.json next to wolf.png, holding the
pieces the pipeline made for that image. wolf.txt is rendered from it
(core.pipeline.render_doc) and is the only file a trainer reads.

    {"version": 1, "trigger": "wolfy",
     "pieces": {"hydra": {"text": "canine, wolf, solo", "made": "2026-12-04 14:02",
                          "model": "RedRocket-Hydra 3.5"},
                "llama-long": {"text": "A grey wolf ...", "made": "...", "model": "...",
                               "prompt": "Reference tags for this image ..."}},
     "issue": ""}

Piece ids: a tagger's or variant-less captioner's backend id ("hydra",
"furrence2"), else "<backend id>-<variant name>" ("llama-long"). Pieces
are raw - no trigger word, tags in spaces form, ", "-separated; only
rendering applies the Output settings, so changing them never needs a
model call. Each piece is "text" plus metadata: "made", "model", and
whatever the backend adds (CaptionOutput.meta - llama's "prompt"), and
"edited" once Review saved a hand edit (when; a redone piece drops it).
trigger: "" = none on purpose, None (key missing) = not set yet. issue:
why the last run couldn't finish the image, "" when it did.

Plain data and file I/O only - no Gradio, no models. Used by the
pipeline's file layer (Batch, CLI) and Review.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

VERSION = 1
SUFFIX = ".xtag.json"


class XtagError(Exception):
    """A caption json that can't be used (broken, from a newer version) -
    the message is user-facing."""


@dataclass
class CaptionDoc:
    trigger: Optional[str] = None
    pieces: dict[str, dict] = field(default_factory=dict)  # piece id -> {"text": ..., metadata}
    issue: str = ""

    def texts(self) -> dict[str, str]:
        """piece id -> text."""
        return {piece: data["text"] for piece, data in self.pieces.items()}


def doc_path(image_path: Path) -> Path:
    return image_path.with_name(f"{image_path.stem}{SUFFIX}")


def made_stamp() -> str:
    """The "made" field's value for a piece made now (local time)."""
    return time.strftime("%Y-%m-%d %H:%M")


def read(image_path: Path) -> Optional[CaptionDoc]:
    """The image's caption json, None if it has none. Raises XtagError for
    one that can't be used - never guesses at a damaged file."""
    return read_path(doc_path(image_path))


def read_path(path: Path) -> Optional[CaptionDoc]:
    """read() by the json's own path (Tools walks jsons whose image may be
    gone)."""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise XtagError(f"can't read {path.name}: {exc}") from exc

    if not isinstance(raw, dict):
        raise XtagError(f"{path.name} isn't a caption json.")
    version = raw.get("version")
    if not isinstance(version, int) or version < 1:
        raise XtagError(f"{path.name} has no valid version.")
    if version > VERSION:
        raise XtagError(f"{path.name} is from a newer XenoTagger (version {version}).")
    trigger = raw.get("trigger")
    pieces = raw.get("pieces", {})
    issue = raw.get("issue", "")
    if trigger is not None and not isinstance(trigger, str):
        raise XtagError(f"{path.name}: \"trigger\" isn't text.")
    if not isinstance(issue, str):
        raise XtagError(f"{path.name}: \"issue\" isn't text.")
    if not isinstance(pieces, dict) or not all(
        isinstance(data, dict) and isinstance(data.get("text"), str) for data in pieces.values()
    ):
        raise XtagError(f"{path.name}: every piece needs a \"text\".")
    return CaptionDoc(trigger=trigger, pieces=pieces, issue=issue)


def write(image_path: Path, doc: CaptionDoc) -> None:
    """Atomic: a crash mid-write leaves the old json, never half a file."""
    path = doc_path(image_path)
    data: dict = {"version": VERSION}
    if doc.trigger is not None:
        data["trigger"] = doc.trigger
    data["pieces"] = doc.pieces
    data["issue"] = doc.issue
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
