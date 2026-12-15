"""Folder maintenance for the Tools tab: importing outside captions,
rewriting wolf.txt, removing pieces, unreadable jsons, deleting the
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
deleted together with its wolf.txt, as in Review. A wolf.txt is never
written empty (Output settings like Tags "none" with only a tag piece):
Rewrite skips such images, Remove pieces deletes the stale wolf.txt. A
json with only tags always gets the plain tag list (txt_text).
Import renders the plain tag list (see import_captions).

Plain data and file I/O only - no Gradio, no models.
"""

from __future__ import annotations

import dataclasses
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
from .pipeline import (
    caption_path, clean_trigger, piece_order, read_caption, render, render_doc, tags_to_text, text_to_tags,
    write_caption,
)

log = logging.getLogger(__name__)

IMPORTED_MODEL = "imported"  # an imported tag piece's "model"
EVERYTHING_ELSE = "*not-made*"  # remove_pieces: every piece the current pipeline doesn't make

# Skip reasons, shown in the summaries as "- 12 without a .txt".
SHARED_NAME = "sharing their name with another image"
NO_JSON = "without a caption json"
HAS_TAGS = "with tags in their caption json already"
MADE_BY_US = "whose .txt holds their captions (made by XenoTagger, not a tag list)"
BROKEN = "with an unreadable caption json (see Scan and fix issues)"
NO_TXT = "without a .txt"
EMPTY_TXT = "with a .txt without tags"
HAS_ISSUE = "whose last run had an issue (see Scan and fix issues)"
UP_TO_DATE = "already up to date"
NOTHING_TO_REMOVE = "without those pieces"
NO_PIECES = "with a caption json without pieces"
EMPTY_RENDER = "whose .txt would be empty with the Output settings"
READABLE = "can be read"
NEWER = "from a newer XenoTagger (kept - not broken)"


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
    run = "" if apply else "dry run: "
    for path in paths:
        if skip and path in skip:
            result.skipped[SHARED_NAME] += 1
            log.debug("Tools: %s%s skipped - %s", run, path.name, SHARED_NAME)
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
            log.debug("Tools: %s%s skipped - %s", run, path.name, detail)
        else:
            result.changed += 1
            result.notes.update(detail or [])
            if not apply:
                log.debug("Tools: dry run: %s would change%s", path.name, f" ({', '.join(detail)})" if detail else "")
    return result


def _images(folder: Path, per_file: Callable[[Path, bool], Outcome], apply: bool) -> ToolResult:
    images = find_images(folder)
    return _walk(images, per_file, apply, skip=name_conflicts(images))


def _jsons(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob(f"*{xtag.SUFFIX}") if p.is_file())


def _json_txt(json_path: Path) -> Path:
    return json_path.with_name(json_path.name[: -len(xtag.SUFFIX)] + ".txt")


def tag_list_cfg(cfg: AppConfig) -> AppConfig:
    """The Output settings for a plain tag list: only tag style and
    separator count - tags always written, the trigger in front (Tags
    "none"/trigger off are about captions, and would empty the file)."""
    return dataclasses.replace(cfg, pipeline_tags_mode="own", pipeline_trigger_on=True)


def txt_text(cfg: AppConfig, backends: list[Backend], doc: xtag.CaptionDoc) -> str:
    """wolf.txt for a json: render_doc with the Output settings - except a
    json with only tags (e.g. imported), which gets the plain tag list."""
    taggers = {b.id for b in backends if b.role == "tagger"}
    if all(p in taggers for p in doc.pieces):
        cfg = tag_list_cfg(cfg)
    return render_doc(cfg, backends, doc.texts(), doc.trigger)


def write_doc(image: Path, cfg: AppConfig, backends: list[Backend], doc: xtag.CaptionDoc) -> None:
    """The json and its wolf.txt after a change - see the module docstring."""
    txt = caption_path(image)
    if not doc.pieces:
        xtag.doc_path(image).unlink(missing_ok=True)
        txt.unlink(missing_ok=True)
        return
    xtag.write(image, doc)
    if doc.issue:
        return
    write_caption(txt, txt_text(cfg, backends, doc))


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


def _one_line(text: str) -> str:
    return " ".join(text.split())


def holds_captions(doc: xtag.CaptionDoc, txt_text: str, tagger: str) -> bool:
    """Whether a wolf.txt contains one of the json's captions - then
    XenoTagger wrote it (with any Output settings), it's no tag list."""
    flat = _one_line(txt_text)
    return any(
        _one_line(data["text"]) and _one_line(data["text"]) in flat
        for piece, data in doc.pieces.items() if piece != tagger
    )


def import_captions(folder: Path, cfg: AppConfig, backends: Iterable[Backend], first_is_trigger: bool,
                    overwrite: bool, delete_txt: bool, apply: bool) -> ToolResult:
    """wolf.txt read as tags -> the tagger's piece (model "imported"):
      - no json: a new one; trigger = the first tag if asked, else unset.
      - a json without tags: they're added; with tags: replaced only with
        overwrite. Either way not when wolf.txt holds the json's captions
        (holds_captions). Other pieces stay; the trigger only changes when
        taken from the first tag.
    Afterwards wolf.txt is deleted (delete_txt) or rewritten as the cleaned
    tag list - only the tag style and separator come from the Output
    settings; tags are always written and the trigger in front (Tags
    "none"/trigger off are about captions, and would empty the file).
    notes: "new" / "added" / "replaced" per image."""
    backends = list(backends)
    tagger = _tagger_id(backends)
    tag_cfg = tag_list_cfg(cfg)

    def one(image: Path, apply: bool) -> Outcome:
        try:
            doc = xtag.read(image)
        except xtag.XtagError:
            return "skip", BROKEN
        txt = caption_path(image)
        if not txt.is_file():
            return "skip", NO_TXT
        text = read_caption(txt)
        if doc is not None:
            if tagger in doc.pieces and not overwrite:
                return "skip", HAS_TAGS
            if holds_captions(doc, text, tagger):
                return "skip", MADE_BY_US
        trigger, names = parse_caption(text, first_is_trigger)
        if not names:
            return "skip", EMPTY_TXT
        kind = "new" if doc is None else ("replaced" if tagger in doc.pieces else "added")
        if apply:
            piece = {"text": tags_to_text(names), "made": xtag.made_stamp(), "model": IMPORTED_MODEL}
            if doc is None:
                doc = xtag.CaptionDoc(trigger=trigger, pieces={tagger: piece})
            else:
                doc.pieces[tagger] = piece  # a replaced piece keeps its place
                if trigger is not None:
                    doc.trigger = trigger
            xtag.write(image, doc)
            if delete_txt:
                txt.unlink()
            else:
                txt.write_text(render(tag_cfg, [], names, doc.trigger or ""), encoding="utf-8")
            log.debug("Tools: imported %s (%s, %d tags)", txt.name, kind, len(names))
        return "change", [kind]

    return _images(folder, one, apply)


def rerender(folder: Path, cfg: AppConfig, backends: Iterable[Backend],
             new_trigger: str, apply: bool) -> ToolResult:
    """Every json's wolf.txt rendered again (txt_text: the Output settings,
    a tags-only json as the plain tag list); new_trigger (when not empty)
    becomes every image's trigger first."""
    backends = list(backends)
    new_trigger = clean_trigger(new_trigger)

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
        text = txt_text(cfg, backends, doc)
        txt = caption_path(image)
        if not text:
            return "skip", EMPTY_RENDER
        if not trigger_changed and txt.is_file() and read_caption(txt) == text:
            return "skip", UP_TO_DATE
        if apply:
            if trigger_changed:
                xtag.write(image, doc)
            txt.write_text(text, encoding="utf-8")
            log.debug("Tools: rewrote %s", txt.name)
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
            return "skip", READABLE
        except xtag.XtagNewer:
            return "skip", NEWER  # not broken - a newer XenoTagger reads it fine
        except xtag.XtagError:
            pass
        if apply:
            path.unlink()
            log.info("Tools: deleted unreadable %s", path.name)
        return "change", None

    result = _walk(_jsons(folder), one, apply)
    result.skipped.pop(READABLE, None)  # the readable ones aren't worth a line
    return result


def delete_jsons(folder: Path, apply: bool) -> ToolResult:
    """Deletes every caption json (readable or not, with or without its
    image); the .txt files stay. notes counts jsons whose image has no
    .txt - those images end up without a caption."""
    def one(path: Path, apply: bool) -> Outcome:
        no_txt = not _json_txt(path).is_file()
        if apply:
            path.unlink()
            log.debug("Tools: deleted %s%s", path.name, " (its image has no .txt)" if no_txt else "")
        return "change", ["no .txt"] if no_txt else None

    return _walk(_jsons(folder), one, apply)
