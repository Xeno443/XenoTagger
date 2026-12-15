"""The Review tab's file logic: a folder's images with their caption
state, one image's caption loaded for editing, and saving the edits back.
Single uses it too: its fresh result is a "json" Loaded that isn't on
disk yet (preview, changed_pieces, piece_label), saved with save_new.

Review is independent of the pipeline's settings: it shows every piece in
an image's caption json (core.xtag), whatever settings or models made it.
Saving rebuilds wolf.txt from every piece in the json (pipeline.render_doc
with the saved Output settings). Recaption is pipeline.process_file on
one image in mode "redo" - recaption_check says when it can't run.

What an image can be (Loaded.kind):
  - "json": wolf.xtag.json exists and is readable - a trigger field and one
    box per piece. A hand-edited piece keeps its metadata and gets
    "edited" (when, xtag.made_stamp). A box saved empty deletes its piece;
    no pieces left deletes the json and wolf.txt (the image is New again).
  - "own": no json - wolf.txt, if there is one, was written outside the
    pipeline (by hand, another tool, v0.8); one box that is wolf.txt.
    Saved empty, wolf.txt is deleted. Also a New image (no files at all).
  - "broken": a json that can't be used (damaged, from a newer version) -
    read-only; Recaption leaves it alone too (Tools handles it).
  - "conflict": shares its caption files with another image (wolf.png +
    wolf.jpg) - read-only, rename one.

Edits come from the UI as (trigger, {piece id: text or None}); None or a
blank text means delete - for the trigger too: saved empty, it's removed
(not set, so an "Only add what's missing" run puts the default back). Change detection compares texts ignoring
surrounding whitespace and line-ending style, so a box nobody touched never
counts as changed. Saving re-reads the json and applies only what changed,
so a Batch run that wrote the same image meanwhile isn't overwritten.

Plain data and file I/O only - no Gradio, no models.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from . import xtag
from .backend import Backend
from .batch import find_images, name_conflicts
from .config import AppConfig
from .pipeline import (
    EMPTY_RESULT, caption_path, piece_order, read_caption, render_doc, tags_to_text, text_to_tags, write_caption,
)

log = logging.getLogger(__name__)

CAPTIONED = "Captioned"
MISSING = "Missing pieces"
OWN = "Own caption"
ERROR = "Error"
NEW = "New"

CONFLICT_MESSAGE = "Another image has the same name, so they'd share their caption files - rename one of them."


@dataclass
class ReviewItem:
    path: Path
    status: str  # one of the labels above
    conflict: bool = False


def item_status(image_path: Path, piece_ids: Iterable[str], conflict: bool = False) -> str:
    """The status label. piece_ids: what an image needs for the saved
    pipeline settings (Plan.required_pieces) - a json without one of them, or without a
    trigger yet, has missing pieces."""
    if conflict:
        return ERROR
    try:
        doc = xtag.read(image_path)
    except xtag.XtagError:
        return ERROR
    if doc is None:
        return OWN if caption_path(image_path).exists() else NEW
    if doc.issue:
        return ERROR
    if doc.trigger is None or any(p not in doc.pieces for p in piece_ids):
        return MISSING
    return CAPTIONED


def scan(directory: Path, piece_ids: Iterable[str]) -> list[ReviewItem]:
    images = find_images(Path(directory))
    conflicts = name_conflicts(images)
    piece_ids = list(piece_ids)
    return [
        ReviewItem(p, item_status(p, piece_ids, p in conflicts), p in conflicts)
        for p in images
    ]


@dataclass
class Loaded:
    """One image's caption as Review shows it - see the module docstring
    for kind. The baseline edits are compared against."""
    kind: str  # "json", "own", "broken", "conflict"
    trigger: Optional[str] = None  # json: as stored (None = not set yet)
    pieces: dict[str, dict] = field(default_factory=dict)  # json: piece id -> data, in piece_order
    issue: str = ""  # json: the last run's issue
    text: str = ""  # own: wolf.txt ("" = none); broken/conflict: wolf.txt, read-only
    error: str = ""  # broken/conflict: why it's read-only
    # The image it was loaded from (load(); None for Single's results) - lets
    # Review refuse a Save from boxes that belong to another image.
    path: Optional[Path] = None


OWN_BOX = ""  # the texts key of an "own" image's one box


def _read_text(path: Path) -> str:
    try:
        return read_caption(path)  # cp1252 captions (older Windows tools) too, not an empty box
    except FileNotFoundError:
        return ""
    except OSError as exc:
        log.warning("Could not read %s: %s", path, exc)
        return ""


def load(image_path: Path, cfg: AppConfig, backends: Iterable[Backend], conflict: bool = False) -> Loaded:
    txt = caption_path(image_path)
    if conflict:
        return Loaded("conflict", text=_read_text(txt), error=CONFLICT_MESSAGE, path=image_path)
    try:
        doc = xtag.read(image_path)
    except xtag.XtagError as exc:
        return Loaded("broken", text=_read_text(txt), error=str(exc), path=image_path)
    if doc is None:
        return Loaded("own", text=_read_text(txt), path=image_path)
    order = piece_order(cfg, backends, doc.pieces)
    return Loaded("json", doc.trigger, {p: doc.pieces[p] for p in order}, doc.issue, path=image_path)


def missing(loaded: Loaded, piece_ids: Iterable[str]) -> list[str]:
    """json: what the saved pipeline settings make that the image doesn't
    have ("trigger" when it has none set) - the "Missing pieces" status."""
    if loaded.kind != "json":
        return []
    return (["trigger"] if loaded.trigger is None else []) + [p for p in piece_ids if p not in loaded.pieces]


def _norm(text: Optional[str]) -> str:
    return (text or "").replace("\r\n", "\n").strip()


def changed_pieces(loaded: Loaded, texts: dict[str, Optional[str]]) -> dict[str, str]:
    """json: piece id -> new text ("" = delete) for every piece whose box
    differs from what was loaded. Pieces missing from texts are unchanged."""
    return {
        piece: _norm(texts[piece])
        for piece, data in loaded.pieces.items()
        if piece in texts and _norm(texts[piece]) != _norm(data["text"])
    }


def is_dirty(loaded: Loaded, trigger: Optional[str], texts: dict[str, Optional[str]]) -> bool:
    """Whether the boxes hold anything Save would write. For "own", the
    one text is texts[OWN_BOX]."""
    if loaded.kind == "own":
        return _norm(texts.get(OWN_BOX)) != _norm(loaded.text)
    if loaded.kind != "json":
        return False
    return _norm(trigger) != _norm(loaded.trigger) or bool(changed_pieces(loaded, texts))


def _tag_pieces(backends: Iterable[Backend]) -> set[str]:
    return {b.id for b in backends if b.role == "tagger"}


def _clean(piece: str, text: str, taggers: set[str]) -> str:
    """A tagger's piece stays in its stored form (tags in spaces form,
    ", "-separated) however it was typed."""
    return tags_to_text(text_to_tags(text)) if piece in taggers else text


def preview(cfg: AppConfig, backends: Iterable[Backend], loaded: Loaded,
            trigger: Optional[str], texts: dict[str, Optional[str]]) -> str:
    """The wolf.txt that saving these boxes would write."""
    if loaded.kind == "own":
        return _norm(texts.get(OWN_BOX))
    if loaded.kind != "json":
        return loaded.text
    backends = list(backends)
    taggers = _tag_pieces(backends)
    pieces = {p: d["text"] for p, d in loaded.pieces.items()}
    for piece, text in changed_pieces(loaded, texts).items():
        if text:
            pieces[piece] = _clean(piece, text, taggers)
        else:
            del pieces[piece]
    return render_doc(cfg, backends, pieces, _norm(trigger)) if pieces else ""


def recaption_check(image_path: Path) -> tuple[Optional[str], Optional[str]]:
    """(why not, trigger word) for Recaption on one image - process_file
    in mode "redo", the saved trigger kept (None = no json yet: the
    config's default). A hand-written wolf.txt or an unreadable json isn't
    recaptioned: why not says so."""
    try:
        doc = xtag.read(image_path)
    except xtag.XtagError:
        return (f"{xtag.doc_path(image_path).name} can't be read - fix or delete it in Tools.", None)
    if doc is None and caption_path(image_path).exists():
        return (f"{caption_path(image_path).name} wasn't made by XenoTagger - delete it here "
                f"(empty the box, Save) or import it in Tools first.", None)
    return None, (doc.trigger if doc else None)


def piece_label(piece: str, data: dict) -> str:
    """A piece box's label: "llama-long · <model> · <made>", plus when it
    was hand-edited."""
    label = " · ".join([piece] + [data[k] for k in ("model", "made") if data.get(k)])
    if data.get("edited"):
        label += f" (edited {data['edited']})"
    return label


@dataclass
class SaveResult:
    ok: bool
    message: str
    reload: bool = False  # the files changed under Review - load the image again
    doc: Optional[xtag.CaptionDoc] = None  # save_new: what was written


def _apply(doc: xtag.CaptionDoc, loaded: Loaded, changes: dict[str, str], backends: list[Backend]) -> None:
    """changed_pieces' result onto doc.pieces: "" deletes the piece, any
    other text replaces it, keeping its metadata and adding "edited"."""
    taggers = _tag_pieces(backends)
    stamp = xtag.made_stamp()
    for piece, text in changes.items():
        if not text:
            doc.pieces.pop(piece, None)
            continue
        # The doc's metadata wins - a Batch may have redone it meanwhile.
        data = dict(doc.pieces.get(piece) or loaded.pieces[piece])
        data["text"] = _clean(piece, text, taggers)
        data["edited"] = stamp
        doc.pieces[piece] = data


def save(image_path: Path, cfg: AppConfig, backends: Iterable[Backend], loaded: Loaded,
         trigger: Optional[str], texts: dict[str, Optional[str]]) -> SaveResult:
    """Writes the edits (nothing if nothing changed). json: the trigger and
    changed pieces onto a fresh read of the json, then wolf.txt rendered
    from it; the issue is kept (only a run that finishes clears it). own:
    wolf.txt as typed."""
    if loaded.kind == "own":
        return _save_own(image_path, texts.get(OWN_BOX))
    if loaded.kind != "json":
        return SaveResult(False, f"{image_path.name} can't be edited here: {loaded.error}")

    changes = changed_pieces(loaded, texts)
    trigger_changed = _norm(trigger) != _norm(loaded.trigger)
    if not changes and not trigger_changed:
        return SaveResult(True, "Nothing to save.")
    try:
        doc = xtag.read(image_path)
    except xtag.XtagError as exc:
        return SaveResult(False, f"Not saved: {exc}", reload=True)
    if doc is None:
        return SaveResult(False, f"Not saved: {xtag.doc_path(image_path).name} is gone.", reload=True)

    backends = list(backends)
    _apply(doc, loaded, changes, backends)
    if trigger_changed:
        doc.trigger = _norm(trigger) or None

    txt = caption_path(image_path)
    if not doc.pieces:
        xtag.doc_path(image_path).unlink(missing_ok=True)
        txt.unlink(missing_ok=True)
        log.info("Review: deleted every piece of %s - removed its caption files", image_path.name)
        return SaveResult(True, f"Every piece deleted - removed {xtag.doc_path(image_path).name} and {txt.name}.")
    xtag.write(image_path, doc)
    text = render_doc(cfg, backends, doc.texts(), doc.trigger)
    write_caption(txt, text)
    log.info("Review: saved %s (%s)%s", image_path.name,
             ", ".join([*changes] + (["trigger"] if trigger_changed else [])), "" if text else f" - {EMPTY_RESULT}")
    return SaveResult(True, f"Saved {txt.name}." if text else f"Saved {xtag.doc_path(image_path).name}. {EMPTY_RESULT}.")


def save_new(txt_path: Path, cfg: AppConfig, backends: Iterable[Backend], loaded: Loaded,
             trigger: str, texts: dict[str, Optional[str]]) -> SaveResult:
    """Single's Save: loaded (kind "json", not on disk) holds the pieces
    the pipeline just made; with the box edits applied they become a fresh
    wolf.xtag.json next to txt_path - replacing one that's there, whatever
    it held - and wolf.txt rendered from it. The trigger is stored as typed
    ("" = none on purpose, like a run with an empty trigger field)."""
    backends = list(backends)
    doc = xtag.CaptionDoc(trigger=_norm(trigger), pieces={p: dict(d) for p, d in loaded.pieces.items()})
    _apply(doc, loaded, changed_pieces(loaded, texts), backends)
    if not doc.pieces:
        return SaveResult(False, "Nothing to save - every box is empty.")
    xtag.write(txt_path, doc)  # xtag only uses the stem: wolf.txt -> wolf.xtag.json
    text = render_doc(cfg, backends, doc.texts(), doc.trigger)
    write_caption(txt_path, text)
    if not text:
        log.info("Single: saved %s - %s", xtag.doc_path(txt_path), EMPTY_RESULT)
        return SaveResult(True, f"Saved {xtag.doc_path(txt_path)}. {EMPTY_RESULT}.", doc=doc)
    log.info("Single: saved %s and %s", txt_path, xtag.doc_path(txt_path).name)
    return SaveResult(True, f"Saved {txt_path} and {xtag.doc_path(txt_path).name}.", doc=doc)


def _save_own(image_path: Path, text: Optional[str]) -> SaveResult:
    if xtag.doc_path(image_path).exists():
        # A run made a json meanwhile - wolf.txt is rendered from it now.
        return SaveResult(False, f"Not saved: {image_path.name} has a caption json now.", reload=True)
    txt = caption_path(image_path)
    text = _norm(text)
    if _norm(_read_text(txt)) == text:
        return SaveResult(True, "Nothing to save.")
    if not text:
        txt.unlink(missing_ok=True)
        log.info("Review: deleted %s", txt.name)
        return SaveResult(True, f"Deleted {txt.name}.")
    txt.write_text(text, encoding="utf-8")
    log.info("Review: saved %s", txt.name)
    return SaveResult(True, f"Saved {txt.name}.")
