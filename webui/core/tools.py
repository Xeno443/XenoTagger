"""Folder maintenance for the Tools tab: importing outside captions,
re-rendering wolf.txt, removing pieces, unreadable jsons, deleting the
jsons to hand a dataset on. No models, no started pipeline needed.

Every tool walks a folder with _walk and runs one per-file function in
two passes: a dry run (apply=False, nothing written) whose ToolResult the
tab shows in its confirmation popup, then the real run (apply=True). The
per-file functions decide the same way in both, so the popup's counts are
what the run does (unless something changes the folder in between).

Images sharing a name (wolf.png + wolf.jpg) are skipped, like Batch does.
After a change, wolf.txt is rendered from the json with the saved Output
settings (pipeline.render_doc) - except for an image whose last run had an
issue, which has no wolf.txt on purpose. A json left without pieces is
deleted together with its wolf.txt, as in Review.

Plain data and file I/O only - no Gradio, no models.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

from . import xtag
from .backend import Backend
from .batch import find_images, name_conflicts
from .config import AppConfig
from .pipeline import caption_path, piece_order, render_doc, tags_to_text, text_to_tags

log = logging.getLogger(__name__)

IMPORTED_MODEL = "imported"  # an imported tag piece's "model"
EVERYTHING_ELSE = "*not-made*"  # remove_pieces: every piece the current pipeline doesn't make

# Skip reasons, shown in the summaries as "- 12 without a .txt".
SHARED_NAME = "sharing their name with another image"
NO_JSON = "without a caption json"
HAS_JSON = "with a caption json already"
BROKEN = "with an unreadable caption json (see Scan and fix issues)"
NO_TXT = "without a .txt"
EMPTY_TXT = "with a .txt without tags"
HAS_ISSUE = "whose last run had an issue (see Scan and fix issues)"
UP_TO_DATE = "already up to date"
NOTHING_TO_REMOVE = "without those pieces"
NO_PIECES = "with a caption json without pieces"


@dataclass
class ToolResult:
    changed: int = 0
    skipped: Counter = field(default_factory=Counter)  # reason -> count
    failed: list[tuple[str, str]] = field(default_factory=list)  # (file name, error)
    notes: Counter = field(default_factory=Counter)  # tool-specific, e.g. removed piece -> count


# A per-file function's answer: ("change", notes) / ("skip", reason).
# Errors are raised (OSError, xtag.XtagError) and counted as failed.
Outcome = tuple[str, object]


def check_folder(text: str) -> tuple[Optional[Path], str]:
    """(folder, "") or (None, why not)."""
    text = (text or "").strip().strip('"')
    if not text:
        return None, "Choose a folder first."
    folder = Path(text)
    if not folder.is_dir():
        return None, f"{folder} isn't a folder."
    return folder, ""


def _walk(paths: Iterable[Path], per_file: Callable[[Path, bool], Outcome], apply: bool,
          skip: Optional[set[Path]] = None) -> ToolResult:
    result = ToolResult()
    for path in paths:
        if skip and path in skip:
            result.skipped[SHARED_NAME] += 1
            continue
        try:
            kind, detail = per_file(path, apply)
        except (OSError, UnicodeDecodeError, xtag.XtagError) as exc:
            result.failed.append((path.name, str(exc)))
            if apply:
                log.warning("Tools: %s failed: %s", path.name, exc)
            continue
        if kind == "skip":
            result.skipped[detail] += 1
        else:
            result.changed += 1
            result.notes.update(detail or [])
    return result


def _images(folder: Path, per_file: Callable[[Path, bool], Outcome], apply: bool) -> ToolResult:
    images = find_images(folder)
    return _walk(images, per_file, apply, skip=name_conflicts(images))


def _jsons(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob(f"*{xtag.SUFFIX}") if p.is_file())


def _json_txt(json_path: Path) -> Path:
    return json_path.with_name(json_path.name[: -len(xtag.SUFFIX)] + ".txt")


def write_doc(image: Path, cfg: AppConfig, backends: list[Backend], doc: xtag.CaptionDoc) -> None:
    """The json and its wolf.txt after a change - see the module docstring."""
    txt = caption_path(image)
    if not doc.pieces:
        xtag.doc_path(image).unlink(missing_ok=True)
        txt.unlink(missing_ok=True)
        return
    xtag.write(image, doc)
    if not doc.issue:
        txt.write_text(render_doc(cfg, backends, doc.texts(), doc.trigger), encoding="utf-8")


def _tagger_id(backends: list[Backend]) -> str:
    return next(b.id for b in backends if b.role == "tagger")


# ------------------------------------------------------------------ the tools

def parse_caption(text: str, first_is_trigger: bool) -> tuple[Optional[str], list[str]]:
    """(trigger, tag names) from an outside caption: comma- or
    line-separated tags, underscored names, duplicates dropped (ignoring
    case). The trigger stays as written; None when not taken from it."""
    parts = [p.strip() for p in re.split(r"[,\n]", text) if p.strip()]
    trigger = parts.pop(0) if first_is_trigger and parts else None
    names: list[str] = []
    seen: set[str] = set()
    for name in text_to_tags(", ".join(parts)):
        if name.lower() not in seen:
            seen.add(name.lower())
            names.append(name)
    return trigger, names


def import_captions(folder: Path, cfg: AppConfig, backends: Iterable[Backend],
                    first_is_trigger: bool, apply: bool) -> ToolResult:
    """Images with a wolf.txt and no json: its tags become the tagger's
    piece (model "imported"), its first tag the trigger if asked (else the
    trigger stays unset), and wolf.txt is rendered from the new json."""
    backends = list(backends)
    tagger = _tagger_id(backends)

    def one(image: Path, apply: bool) -> Outcome:
        try:
            if xtag.read(image) is not None:
                return "skip", HAS_JSON
        except xtag.XtagError:
            return "skip", BROKEN
        txt = caption_path(image)
        if not txt.is_file():
            return "skip", NO_TXT
        trigger, names = parse_caption(txt.read_text(encoding="utf-8"), first_is_trigger)
        if not names:
            return "skip", EMPTY_TXT
        if apply:
            piece = {"text": tags_to_text(names), "made": xtag.made_stamp(), "model": IMPORTED_MODEL}
            write_doc(image, cfg, backends, xtag.CaptionDoc(trigger=trigger, pieces={tagger: piece}))
            log.debug("Tools: imported %s (%d tags)", txt.name, len(names))
        return "change", None

    return _images(folder, one, apply)


def rerender(folder: Path, cfg: AppConfig, backends: Iterable[Backend],
             new_trigger: str, apply: bool) -> ToolResult:
    """Every json's wolf.txt rendered again with the saved Output settings;
    new_trigger (when not empty) becomes every image's trigger first."""
    backends = list(backends)
    new_trigger = (new_trigger or "").strip()

    def one(image: Path, apply: bool) -> Outcome:
        try:
            doc = xtag.read(image)
        except xtag.XtagError:
            return "skip", BROKEN
        if doc is None:
            return "skip", NO_JSON
        if doc.issue:
            return "skip", HAS_ISSUE
        if not doc.pieces:
            return "skip", NO_PIECES
        trigger_changed = bool(new_trigger) and doc.trigger != new_trigger
        if trigger_changed:
            doc.trigger = new_trigger
        text = render_doc(cfg, backends, doc.texts(), doc.trigger)
        txt = caption_path(image)
        if not trigger_changed and txt.is_file() and txt.read_text(encoding="utf-8") == text:
            return "skip", UP_TO_DATE
        if apply:
            if trigger_changed:
                xtag.write(image, doc)
            txt.write_text(text, encoding="utf-8")
            log.debug("Tools: re-rendered %s", txt.name)
        return "change", None

    return _images(folder, one, apply)


def piece_ids_in(folder: Path, cfg: AppConfig, backends: Iterable[Backend]) -> list[str]:
    """Every piece id in the folder's readable jsons, in piece_order."""
    found: set[str] = set()
    for path in _jsons(folder):
        try:
            doc = xtag.read_path(path)
        except xtag.XtagError:
            continue
        if doc:
            found.update(doc.pieces)
    return piece_order(cfg, backends, found)


def remove_pieces(folder: Path, cfg: AppConfig, backends: Iterable[Backend],
                  which: str, keep: Iterable[str], apply: bool) -> ToolResult:
    """which: a piece id, or EVERYTHING_ELSE = every piece not in keep (the
    current pipeline's Plan.required_pieces). notes: removed piece -> count."""
    backends = list(backends)
    keep = set(keep)

    def one(image: Path, apply: bool) -> Outcome:
        try:
            doc = xtag.read(image)
        except xtag.XtagError:
            return "skip", BROKEN
        if doc is None:
            return "skip", NO_JSON
        gone = [p for p in doc.pieces if (p not in keep if which == EVERYTHING_ELSE else p == which)]
        if not gone:
            return "skip", NOTHING_TO_REMOVE
        if apply:
            for p in gone:
                del doc.pieces[p]
            write_doc(image, cfg, backends, doc)
            log.debug("Tools: removed %s from %s", ", ".join(gone), image.name)
        return "change", gone

    return _images(folder, one, apply)


@dataclass
class ScanReport:
    broken: list[tuple[str, str]] = field(default_factory=list)  # (json name, why)
    issues: list[tuple[str, str]] = field(default_factory=list)  # (image name, issue)
    shared: list[str] = field(default_factory=list)  # image names
    own: int = 0  # images with a wolf.txt and no json
    images: int = 0


def scan(folder: Path) -> ScanReport:
    report = ScanReport()
    images = find_images(folder)
    report.images = len(images)
    report.shared = [p.name for p in sorted(name_conflicts(images))]
    for path in _jsons(folder):
        try:
            xtag.read_path(path)
        except xtag.XtagError as exc:
            report.broken.append((path.name, str(exc)))
    for image in images:
        try:
            doc = xtag.read(image)
        except xtag.XtagError:
            continue
        if doc is None:
            report.own += caption_path(image).is_file()
        elif doc.issue:
            report.issues.append((image.name, doc.issue))
    return report


def delete_broken(folder: Path, apply: bool) -> ToolResult:
    """Deletes the jsons that can't be read; the image's wolf.txt stays (it
    then counts as the image's own caption)."""
    def one(path: Path, apply: bool) -> Outcome:
        try:
            xtag.read_path(path)
            return "skip", "can be read"
        except xtag.XtagError:
            pass
        if apply:
            path.unlink()
            log.info("Tools: deleted unreadable %s", path.name)
        return "change", None

    result = _walk(_jsons(folder), one, apply)
    result.skipped.clear()  # the readable ones aren't worth a line
    return result


def delete_jsons(folder: Path, apply: bool) -> ToolResult:
    """Deletes every caption json (readable or not, with or without its
    image); the .txt files stay. notes counts jsons whose image has no
    .txt - those images end up without a caption."""
    def one(path: Path, apply: bool) -> Outcome:
        no_txt = not _json_txt(path).is_file()
        if apply:
            path.unlink()
        return "change", ["no .txt"] if no_txt else None

    return _walk(_jsons(folder), one, apply)
