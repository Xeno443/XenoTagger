"""The caption pipeline: which backends run (Settings -> Pipeline, the
pipeline_* config keys), starting/stopping them, turning one image into
pieces, and rendering the caption file from those pieces.

Backend-neutral like core.lifecycle: callers pass the backend list
(backends.BACKENDS), core/ never imports backends/.

Layers, bottom up:
  - make_plan(): config -> ordered Steps (the tagger first, then every
    captioner's checked variants in registry order), or the problems that
    stop it from running. Read-only, loads nothing.
  - start_pipeline()/stop_pipeline(): load/unload the plan's backends.
    Start is all-or-nothing (a failed load unloads what this start already
    loaded) in fixed-before-adaptive VRAM order; stop unloads in reverse,
    only what the pipeline loaded - a llama-server this app didn't start
    is never stopped (Backend.unload already guarantees that).
  - caption_pieces(): one image -> pieces, no file I/O (Single works on
    uploads). Pieces passed in as existing are reused, not regenerated.
    piece_data() turns a new piece into its caption json entry.
  - render()/render_doc(): pieces -> caption text, no models. render() is
    also the Pipeline tab's preview; render_doc() renders every piece
    given (a whole caption json) in the one fixed order (piece_order,
    also Review's box order).
  - process_file(): the file layer for Batch/CLI - read the image's
    caption json, caption what the mode asks for, write the json, render
    <stem>.txt from every piece in it.

Files for wolf.png: wolf.xtag.json holds the trigger word, the pieces and
the last run's issue (format in core.xtag); wolf.txt is rendered from it
- the only file a trainer reads.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

from . import xtag
from .backend import Backend, BackendError, CaptionOutput, ImageInput, Interrupted, Tag
from .config import LIMITS, AppConfig
from .lifecycle import load_order, load_with_coexistence

log = logging.getLogger(__name__)

TAGS_MODES = LIMITS["pipeline_tags_mode"].choices  # ("own", "append", "none")
TAG_STYLES = LIMITS["pipeline_tag_style"].choices  # ("spaces", "underscores")
# process_file's modes for an image that already has pieces: make only
# what's missing / redo the plan's pieces, keep the others.
MODES = ("missing", "redo")
# Variant names end up in piece ids (llama-<name>) - kept file-name safe.
_VARIANT_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,40}")

# How much of a cut-off caption's end the error quotes (characters).
CUT_OFF_TAIL = 200


# ------------------------------------------------------------------ plan

@dataclass(frozen=True)
class Step:
    backend: Backend
    piece: str  # piece id, its key in the caption json
    label: str  # for progress/errors, e.g. "llama-server short"
    variant: str = ""  # the variant's setting, passed to caption()
    uses_tags: bool = False


@dataclass
class Plan:
    cfg: AppConfig  # the config the plan was made from - every call uses this one
    tagger: Optional[Step]
    captioners: list[Step]
    backends: list[Backend]  # distinct, in load order
    problems: list[str] = field(default_factory=list)
    registry: list[Backend] = field(default_factory=list)  # every backend, registry order (render_doc)
    models: dict[str, str] = field(default_factory=dict)  # backend id -> model_name(), set at start
    # Whose piece holds the tags the captioners get: the running tagger, or
    # - with no tagger set to Run - the registry's tagger, whose piece is
    # then only read from the image's json (tags from earlier runs, typed
    # in, imported). None when nothing uses tags.
    tag_backend: Optional[Backend] = None

    @property
    def steps(self) -> list[Step]:
        return ([self.tagger] if self.tagger else []) + self.captioners

    @property
    def piece_ids(self) -> list[str]:
        """Every piece this plan makes per image (the trigger word isn't
        a piece - process_file handles it)."""
        return [s.piece for s in self.steps]

    @property
    def tags_from_json(self) -> bool:
        """No tagger runs, but a step needs tags - they come only from the
        image's json; an image without them fails those steps."""
        return self.tagger is None and self.tag_backend is not None

    @property
    def required_pieces(self) -> list[str]:
        """piece_ids plus, when tags_from_json, the tag piece - what an
        image needs to be complete for this plan (Review's "Missing")."""
        return self.piece_ids + ([self.tag_backend.id] if self.tags_from_json else [])


def variants_for(cfg: AppConfig, backend: Backend) -> list[dict]:
    """The backend's variants from the config, normalized - a hand-edited
    settings.json can hold anything. Missing = one "default" variant."""
    raw = cfg.pipeline_variants.get(backend.id) if isinstance(cfg.pipeline_variants, dict) else None
    if raw is None:
        return [{"name": "default", "on": True, "value": backend.default_variant_value(cfg)}]
    if not isinstance(raw, list):
        return []
    return [
        {"name": str(v.get("name", "")).strip(), "on": bool(v.get("on", True)), "value": str(v.get("value", ""))}
        for v in raw if isinstance(v, dict)
    ]


def make_plan(cfg: AppConfig, backends: Iterable[Backend]) -> Plan:
    backends = list(backends)
    by_id = {b.id: b for b in backends}
    problems: list[str] = []

    run = cfg.pipeline_run if isinstance(cfg.pipeline_run, list) else []
    for backend_id in run:
        if backend_id not in by_id:
            problems.append(f"Unknown backend \"{backend_id}\" in the pipeline settings.")
    selected = [b for b in backends if b.id in run]  # registry order, no duplicates

    taggers = [b for b in selected if b.role == "tagger"]
    if len(taggers) > 1:
        problems.append(f"Only one tagger can run at a time ({', '.join(b.label for b in taggers)}).")
    tagger = Step(taggers[0], taggers[0].id, taggers[0].label) if taggers else None

    captioners: list[Step] = []
    for b in selected:
        if b.role != "captioner":
            continue
        if not b.variant_label:
            captioners.append(Step(b, b.id, b.label, uses_tags=b.variant_uses_tags(cfg, "")))
            continue
        checked = [v for v in variants_for(cfg, b) if v["on"]]
        if not checked:
            problems.append(f"{b.label}: no variant is checked.")
        seen: set[str] = set()
        for v in checked:
            name = v["name"]
            if not _VARIANT_NAME_RE.fullmatch(name):
                problems.append(
                    f"{b.label} variant \"{name}\": names can only use letters, digits, - and _ "
                    f"(up to 40) - they name the caption pieces."
                )
                continue
            if name.lower() in seen:  # unique ignoring case, like file names
                problems.append(f"{b.label}: two variants are named \"{name}\".")
                continue
            seen.add(name.lower())
            captioners.append(Step(
                b, f"{b.id}-{name}", f"{b.label} {name}", variant=v["value"],
                uses_tags=b.variant_uses_tags(cfg, v["value"]),
            ))

    if not tagger and not captioners and not problems:
        problems.append("Nothing is set to run.")
    # No tagger set to Run: tags come from each image's json, stored under
    # the registry's tagger piece - only impossible without any tagger.
    tag_backend = tagger.backend if tagger else None
    if not tagger and any(s.uses_tags for s in captioners):
        tag_backend = next((b for b in backends if b.role == "tagger"), None)
        if tag_backend is None:
            problems += [f"{s.label} needs tags, but there's no tagger." for s in captioners if s.uses_tags]
    for b in selected:
        if problem := b.setup_problem(cfg):
            problems.append(problem)
    if cfg.pipeline_tags_mode not in TAGS_MODES:
        problems.append(f"Unknown tag handling \"{cfg.pipeline_tags_mode}\".")
    if cfg.pipeline_tag_style not in TAG_STYLES:
        problems.append(f"Unknown tag style \"{cfg.pipeline_tag_style}\".")

    return Plan(cfg, tagger, captioners, load_order(selected), problems, registry=backends, tag_backend=tag_backend)


# ------------------------------------------------------------------ start/stop

@dataclass
class Progress:
    message: str
    done: bool = False  # the last one of a start/stop
    ok: bool = True  # only meaningful when done


@dataclass
class PipelineStatus:
    state: str  # "stopped", "starting", "started", "stopping"
    plan: Optional[Plan]  # what's running (also while starting/stopping)
    message: str  # the latest start/stop progress line, then its outcome


_lock = threading.Lock()  # guards the four below; never held while loading
_state = "stopped"
_plan: Optional[Plan] = None
_loaded: list[Backend] = []  # what this pipeline loaded, in load order
_message = ""


def status() -> PipelineStatus:
    with _lock:
        return PipelineStatus(_state, _plan, _message)


def running_plan() -> Optional[Plan]:
    """The plan to caption with - None unless the pipeline is started."""
    with _lock:
        return _plan if _state == "started" else None


def not_ready() -> list[str]:
    """Labels of the started pipeline's backends that aren't usable any
    more (crashed worker, server gone). Empty when stopped."""
    plan = running_plan()
    if plan is None:
        return []
    return [b.label for b in plan.backends if not b.is_ready(plan.cfg)]


def _set(state: str, plan: Optional[Plan], message: str) -> None:
    global _state, _plan, _message
    with _lock:
        _state, _plan, _message = state, plan, message


def _note(message: str) -> Progress:
    """A progress line, also kept as status().message - so a UI polling
    status() (another browser tab, the 2s timer) shows it live too."""
    global _message
    with _lock:
        _message = message
    return Progress(message)


def _unload_all(plan: Plan) -> Iterator[Progress]:
    while _loaded:
        backend = _loaded.pop()
        yield _note(f"Stopping {backend.label}...")
        try:
            backend.unload(plan.cfg)
        except Exception:  # noqa: BLE001 - keep stopping the others
            log.exception("Unloading %s failed", backend.label)


def start_pipeline(cfg: AppConfig, backends: Iterable[Backend]) -> Iterator[Progress]:
    """A generator of progress messages for a UI to show; the last one has
    done=True. Loads nothing if the plan has problems or the pipeline isn't
    stopped."""
    global _state, _plan, _message
    backends = list(backends)
    plan = make_plan(cfg, backends)
    # Decide under the lock, yield outside it: the caller may well read
    # status() between two progress lines, which takes the same lock.
    refusal: Optional[Progress] = None
    with _lock:
        if _state != "stopped":
            refusal = Progress(f"The pipeline is already {_state}.", done=True, ok=_state == "started")
        elif plan.problems:
            refusal = Progress("Can't start the pipeline: " + " ".join(plan.problems), done=True, ok=False)
            _message = refusal.message
        else:
            _state, _plan, _message = "starting", plan, ""
    if refusal is not None:
        yield refusal
        return
    log.info("Starting pipeline: %s", ", ".join(b.label for b in plan.backends))

    try:
        for backend in plan.backends:
            # Listed before loading, so an abort mid-load still unloads it
            # (unload() of something not loaded is a no-op).
            _loaded.append(backend)
            message = ""
            for step in load_with_coexistence(backend, backends, cfg):
                yield _note(step.message)
                message = step.message
            if not backend.is_ready(cfg):
                log.warning("Pipeline start failed at %s: %s", backend.label, message)
                yield from _unload_all(plan)
                final = f"Couldn't start the pipeline - {message}"
                _set("stopped", None, final)
                yield Progress(final, done=True, ok=False)
                return
    except BaseException:
        # The caller stopped iterating (closed generator) or a load raised -
        # never leave the state stuck at "starting" with models loaded.
        log.warning("Pipeline start aborted - unloading what was loaded")
        for _ in _unload_all(plan):
            pass
        _set("stopped", None, "Pipeline start was aborted.")
        raise

    plan.models = {b.id: _model_name(b, cfg) for b in plan.backends}
    final = "Pipeline started: " + ", ".join(b.label for b in plan.backends) + "."
    _set("started", plan, final)
    log.info(final)
    _log_plan(plan)
    yield Progress(final, done=True)


def _log_plan(plan: Plan) -> None:
    """What the started pipeline runs with - every caption until the next
    start uses exactly this (Plan.cfg)."""
    cfg = plan.cfg
    for b in plan.backends:
        log.info("  %s: model %s; %s", b.label, plan.models.get(b.id) or "?", b.describe_settings(cfg) or "-")
    for step in plan.steps:
        variant = " ".join(step.variant.split())
        log.info("  step %s%s%s", step.piece, " (uses tags)" if step.uses_tags else "",
                 f": {variant[:100]}{'...' if len(variant) > 100 else ''}" if variant else "")
        if len(variant) > 100:
            log.debug("  step %s full %s: %s", step.piece, step.backend.variant_label.lower(), step.variant)
    if plan.tags_from_json:
        log.info("  tags: read from each image's caption json (%s isn't set to Run)", plan.tag_backend.label)
    log.info(
        "  output: trigger %s (%r), tags %s, separator %r, %s",
        "on" if cfg.pipeline_trigger_on else "off", cfg.trigger_word, cfg.pipeline_tags_mode,
        cfg.pipeline_tag_separator, cfg.pipeline_tag_style,
    )


def _model_name(backend: Backend, cfg: AppConfig) -> str:
    try:
        return backend.model_name(cfg)
    except Exception:  # noqa: BLE001 - metadata only, never fails a start
        log.exception("model_name() of %s failed", backend.label)
        return ""


def stop_pipeline() -> Iterator[Progress]:
    """Unloads everything start_pipeline loaded, in reverse order."""
    global _state
    refusal: Optional[Progress] = None
    with _lock:  # decide under the lock, yield outside it - see start_pipeline
        if _state != "started":
            refusal = Progress(
                "The pipeline isn't running." if _state == "stopped" else f"The pipeline is {_state}, wait for it.",
                done=True, ok=_state == "stopped",
            )
        else:
            _state = "stopping"
        plan = _plan
    if refusal is not None:
        yield refusal
        return
    assert plan is not None
    log.info("Stopping pipeline")
    try:
        yield from _unload_all(plan)
    finally:
        # Same reasoning as start: a closed generator still finishes the
        # job instead of leaving "stopping" behind.
        for _ in _unload_all(plan):
            pass
        _set("stopped", None, "Pipeline stopped.")
    yield Progress("Pipeline stopped.", done=True)


# ------------------------------------------------------------------ one image

def tags_to_text(names: list[str]) -> str:
    """Tag piece content: underscored names -> "looking at viewer, solo"."""
    return ", ".join(name.replace("_", " ") for name in names)


def text_to_tags(text: str) -> list[str]:
    """Inverse of tags_to_text, tolerant of hand edits (newlines, extra
    spaces). e621 names never contain spaces, so this is lossless."""
    return ["_".join(t.split()) for t in re.split(r"[,\n]", text) if t.strip()]


@dataclass
class ImageResult:
    pieces: dict[str, str]  # every piece now available: reused + new
    new: list[str] = field(default_factory=list)  # piece ids generated this time
    errors: list[str] = field(default_factory=list)  # one line per failed step
    interrupted: bool = False
    outputs: dict[str, CaptionOutput] = field(default_factory=dict)  # new caption pieces' details
    made: dict[str, str] = field(default_factory=dict)  # new pieces: when each was made (xtag.made_stamp)
    seconds: dict[str, float] = field(default_factory=dict)  # every step that ran (also failed ones): its time

    @property
    def complete(self) -> bool:
        return not self.errors and not self.interrupted


def timing_summary(result: ImageResult) -> str:
    """'23.4s: hydra 0.4s, llama-short 12.1s (412 tokens, 34.0 tok/s)' -
    for the callers' log lines. "" when nothing ran."""
    if not result.seconds:
        return ""
    parts = []
    for piece, seconds in result.seconds.items():
        out = result.outputs.get(piece)
        extra = ""
        if out is not None and out.tokens:
            extra = f" ({out.tokens} tokens" + (f", {out.tokens_per_second:.1f} tok/s)" if out.tokens_per_second else ")")
        parts.append(f"{piece} {seconds:.1f}s{extra}")
    return f"{sum(result.seconds.values()):.1f}s: " + ", ".join(parts)


def unexpected(exc: BaseException) -> str:
    """An error no backend expected, as an image's error text."""
    return f"unexpected error ({type(exc).__name__}): {exc}"


def caption_pieces(
    plan: Plan,
    image: ImageInput,
    existing: Optional[dict[str, str]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    on_stage: Optional[Callable[[str], None]] = None,
) -> ImageResult:
    """Runs every step whose piece isn't in `existing`. A failed step is
    recorded in errors and the rest still run, except steps that need tags
    when there are none (the tagger failed, or - with no tagger running -
    `existing` has no tag piece). should_stop is checked between
    steps and passed into caption() (llama stops mid-caption); stopping
    sets interrupted and skips the remaining steps. Never raises for a
    failing step - an unexpected error (not a BackendError) is recorded
    like a BackendError, with its traceback in the log."""
    cfg = plan.cfg
    result = ImageResult(pieces=dict(existing or {}))
    name = "upload" if isinstance(image, bytes) else Path(image).name
    if reused := [s.piece for s in plan.steps if s.piece in result.pieces]:
        log.debug("%s: reusing %s", name, ", ".join(reused))

    def stopping() -> bool:
        if should_stop is not None and should_stop():
            result.interrupted = True
        return result.interrupted

    tags: Optional[list[Tag]] = None
    if (step := plan.tagger) is not None:
        if step.piece in result.pieces:
            tags = step.backend.tags_from_names(cfg, text_to_tags(result.pieces[step.piece]))
        elif not stopping():
            if on_stage:
                on_stage(step.label)
            start = time.monotonic()
            try:
                tags = step.backend.tag(cfg, image)
                result.pieces[step.piece] = tags_to_text([t.name for t in tags])
                result.new.append(step.piece)
                result.made[step.piece] = xtag.made_stamp()
                log.debug("%s: %s made %d tags", name, step.label, len(tags))
            except BackendError as exc:
                log.warning("%s: %s failed: %s", name, step.label, exc)
                result.errors.append(f"{step.label}: {exc}")
            except Exception as exc:  # noqa: BLE001 - one bad image (a decompression bomb, a truncated
                # file, ...) fails its step, never the whole batch
                log.exception("%s: %s failed unexpectedly", name, step.label)
                result.errors.append(f"{step.label}: {unexpected(exc)}")
            result.seconds[step.piece] = time.monotonic() - start
    elif plan.tags_from_json:
        names = text_to_tags(result.pieces.get(plan.tag_backend.id, ""))
        if names:
            tags = plan.tag_backend.tags_from_names(cfg, names)
        log.debug("%s: %d tag(s) from the caption json", name, len(names))

    for step in plan.captioners:
        if step.piece in result.pieces:
            continue
        if stopping():
            break
        if step.uses_tags and tags is None:
            why = ("the tagger failed" if plan.tagger is not None
                   else f"{plan.tag_backend.label} is off and the image has none")
            log.warning("%s: %s skipped - it needs tags, but %s", name, step.label, why)
            result.errors.append(f"{step.label}: skipped - it needs tags, but {why}.")
            continue
        if on_stage:
            on_stage(step.label)
        start = time.monotonic()
        try:
            out = step.backend.caption(cfg, image, variant=step.variant, tags=tags, should_stop=should_stop)
        except Interrupted:
            log.info("%s: interrupted during %s after %.1fs", name, step.label, time.monotonic() - start)
            result.interrupted = True
            break
        except BackendError as exc:
            log.warning("%s: %s failed: %s", name, step.label, exc)
            result.errors.append(f"{step.label}: {exc}")
            result.seconds[step.piece] = time.monotonic() - start
            continue
        except Exception as exc:  # noqa: BLE001 - see the tagger step
            log.exception("%s: %s failed unexpectedly", name, step.label)
            result.errors.append(f"{step.label}: {unexpected(exc)}")
            result.seconds[step.piece] = time.monotonic() - start
            continue
        result.seconds[step.piece] = time.monotonic() - start
        log.debug("%s: %s done in %.1fs (%s), %d chars", name, step.label, result.seconds[step.piece],
                  out.note or "-", len(out.text))
        # A cut-off or empty caption is never kept as a piece - the next
        # run would reuse it instead of trying again.
        if not out.text.strip() and out.reasoning:
            # A thinking model that never got to the caption: its
            # reasoning's end says what it was busy with.
            tail = " ".join(out.reasoning.split())[-CUT_OFF_TAIL:]
            how = "cut off while still thinking" if out.truncated else "only thought, never answered"
            log.warning("%s: %s %s (%s)", name, step.label, how, out.note)
            result.errors.append(
                f"{step.label}: {how} ({out.note}), no caption written. Its thinking ended with: "
                f"\"...{tail}\" - turn off \"Let the model think\" on the Llama page, or raise Max tokens "
                f"and Context size."
            )
            continue
        if out.truncated:
            # The end of what it wrote tells a loop (the same phrase over
            # and over) from a caption that's simply too long.
            tail = " ".join(out.text.split())[-CUT_OFF_TAIL:]
            log.warning("%s: %s cut off (%s), it ended with: ...%s", name, step.label, out.note, tail)
            result.errors.append(
                f"{step.label}: cut off ({out.note}). It ended with: \"...{tail}\" - if that repeats "
                f"itself, the model looped (try Repetition penalty or a higher Temperature on the "
                f"Llama page), otherwise raise Max tokens."
            )
            continue
        if not out.text.strip():
            log.warning("%s: %s returned an empty caption (%s)", name, step.label, out.note)
            result.errors.append(f"{step.label}: returned an empty caption.")
            continue
        result.pieces[step.piece] = out.text.strip()
        result.new.append(step.piece)
        result.outputs[step.piece] = out
        result.made[step.piece] = xtag.made_stamp()
    return result


# ------------------------------------------------------------------ render

def clean_trigger(trigger: Optional[str]) -> str:
    """A trigger word on one line: line breaks and runs of whitespace become
    one space - a line break would split every caption line in two, which
    a trainer reads as two captions."""
    return " ".join((trigger or "").split())


def render(cfg: AppConfig, captions: list[str], tag_names: Optional[list[str]], trigger: str) -> str:
    """The caption file's text: one line per caption (each folded onto one
    line - a trainer reading lines as separate captions must not split
    one), tags per pipeline_tags_mode, the trigger word in front of every
    line unless pipeline_trigger_on is off or the line already starts
    with it. tag_names are underscored, None = no tagger ran."""
    lines = [" ".join(c.split()) for c in captions if c.strip()]

    tag_text = ""
    if tag_names:
        names = tag_names if cfg.pipeline_tag_style == "underscores" else [n.replace("_", " ") for n in tag_names]
        tag_text = cfg.pipeline_tag_separator.join(names)
    if tag_text and cfg.pipeline_tags_mode == "append" and lines:
        lines = [f"{line} {tag_text}" for line in lines]
    elif tag_text and cfg.pipeline_tags_mode != "none":
        lines.append(tag_text)

    trigger = clean_trigger(trigger)
    if cfg.pipeline_trigger_on and trigger:
        lines = [
            line if line.lower() == trigger.lower() or line.lower().startswith(f"{trigger.lower()},")
            else f"{trigger}, {line}"
            for line in lines
        ] or [trigger]
    return "\n".join(lines)


def piece_order(cfg: AppConfig, backends: Iterable[Backend], piece_ids: Iterable[str]) -> list[str]:
    """The one order for a caption json's pieces (wolf.txt's lines,
    Review's boxes): registry order; a backend's variants in its current
    variant-list order (cfg), ones no longer in it alphabetically after
    those; pieces of no known backend last, alphabetically."""
    remaining = set(piece_ids)
    order: list[str] = []
    for b in backends:
        if not b.variant_label:
            if b.id in remaining:
                order.append(b.id)
                remaining.discard(b.id)
            continue
        prefix = f"{b.id}-"
        for v in variants_for(cfg, b):
            if f"{prefix}{v['name']}" in remaining:
                order.append(f"{prefix}{v['name']}")
                remaining.discard(f"{prefix}{v['name']}")
        leftovers = sorted(p for p in remaining if p.startswith(prefix))
        order += leftovers
        remaining.difference_update(leftovers)
    return order + sorted(remaining)


def render_doc(cfg: AppConfig, backends: Iterable[Backend], pieces: dict[str, str], trigger: Optional[str]) -> str:
    """render() for every piece given - whatever settings or models made
    them, so the same json always renders the same wolf.txt. A tagger's
    piece is the tag line (several taggers' tags are merged), the rest are
    captions in piece_order."""
    backends = list(backends)
    taggers = {b.id for b in backends if b.role == "tagger"}
    tag_names: Optional[list[str]] = None
    captions: list[str] = []
    for piece in piece_order(cfg, backends, pieces):
        if piece in taggers:
            names = text_to_tags(pieces[piece])
            tag_names = names if tag_names is None else tag_names + [n for n in names if n not in tag_names]
        else:
            captions.append(pieces[piece])
    return render(cfg, captions, tag_names, trigger or "")


# ------------------------------------------------------------------ files

def caption_path(image_path: Path) -> Path:
    return image_path.with_suffix(".txt")


EMPTY_RESULT = "Empty result"  # shown when the Output settings make nothing from the pieces


def read_caption(txt_path: Path) -> str:
    """A .txt caption's text: UTF-8 (with or without a BOM - what we
    write), else cp1252 - older Windows tools save captions that way, and
    showing them garbled beats showing nothing. Raises OSError."""
    data = txt_path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        log.debug("%s isn't UTF-8 - read as cp1252", txt_path.name)
        return data.decode("cp1252", errors="replace")


def write_caption(txt_path: Path, text: str) -> None:
    """wolf.txt is exactly what the Output settings make from the json -
    nothing (e.g. only tags, and Tags "none") means no wolf.txt: never an
    empty file, an old one is deleted. The json keeps every piece."""
    if text:
        txt_path.write_text(text, encoding="utf-8")
    else:
        txt_path.unlink(missing_ok=True)


def piece_data(plan: Plan, result: ImageResult, piece: str) -> dict:
    """A piece made this time (in result.new) as its caption json entry:
    text, made, model, plus the backend's CaptionOutput.meta (core.xtag).
    process_file and Single's Save both store pieces this way."""
    backend_id = next(s.backend.id for s in plan.steps if s.piece == piece)
    data = {"text": result.pieces[piece], "made": result.made[piece], "model": plan.models.get(backend_id, "")}
    out = result.outputs.get(piece)
    if out is not None:
        data.update({k: v for k, v in out.meta.items() if k not in data})
    return data


OWN_CAPTION_REASON = "has its own caption (not made by XenoTagger)"  # FileResult.reason, counted by Batch


@dataclass
class FileResult:
    status: str  # "done", "skipped", "failed", "interrupted"
    image: ImageResult
    text: Optional[str] = None  # the rendered caption, when done
    reason: str = ""  # for "skipped"


def process_file(
    plan: Plan,
    image_path: Path,
    trigger_word: Optional[str] = None,
    mode: str = "missing",
    should_stop: Optional[Callable[[], bool]] = None,
    on_stage: Optional[Callable[[str], None]] = None,
) -> FileResult:
    """One image on disk. By mode (MODES):
      - "missing": makes only the plan's pieces the json doesn't have yet
        (a variant added since, an image new to the folder, a resumed
        run), keeps everything else. Nothing to make, the trigger
        unchanged and <stem>.txt there: skipped.
      - "redo": remakes every piece the plan makes, keeps the json's
        other pieces. With no tagger running, the json's tags are kept
        and used (redo = new captions, same tags).
    Then <stem>.txt is rendered from every piece in the json (render_doc).

    trigger_word is the Batch field (None = the config's default): filled,
    it becomes the image's trigger in both modes; empty, "missing" keeps
    the image's trigger and "redo" clears it.

    Never touched (skipped, Tools handles them): a <stem>.txt without a
    json - captioned outside the pipeline (by hand, another tool, v0.8) -
    and a json that can't be read.

    A step failing keeps the pieces that worked and writes the json with
    its issue, but no <stem>.txt - the next "missing" run makes only what
    failed. Interrupted: "missing" keeps the pieces made so far; "redo"
    writes nothing, so the image stays as it was.

    The json is read again right before writing and only this run's
    changes go in (save() below) - Review edits made while the image was
    being captioned survive. A file that can't be written (read-only,
    locked) fails the image ("failed"), it never raises."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    cfg = plan.cfg
    txt_path = caption_path(image_path)
    try:
        doc = xtag.read(image_path)
    except xtag.XtagError as exc:
        log.warning("Skipping %s: %s", image_path.name, exc)
        return FileResult("failed", ImageResult({}, errors=[str(exc)]))
    if doc is None and txt_path.exists():
        log.debug("%s: skipped - has its own caption", image_path.name)
        return FileResult("skipped", ImageResult({}), reason=OWN_CAPTION_REASON)
    doc = doc or xtag.CaptionDoc()
    log.debug("%s: mode %s, json pieces: %s, trigger in json: %r", image_path.name, mode,
              ", ".join(doc.pieces) or "none", doc.trigger)

    field_trigger = clean_trigger(cfg.trigger_word if trigger_word is None else trigger_word)
    if field_trigger:
        trigger = field_trigger
    elif mode == "redo":
        trigger = ""
    else:
        trigger = doc.trigger or ""

    reuse = doc.texts()
    if mode == "redo":
        for piece in plan.piece_ids:
            reuse.pop(piece, None)
    elif (doc.trigger == trigger and all(p in doc.pieces for p in plan.piece_ids)
          and txt_path.exists()):
        log.debug("%s: skipped - already captioned", image_path.name)
        return FileResult("skipped", ImageResult(reuse), reason="already captioned")
    trigger_changed = doc.trigger != trigger
    if trigger_changed:
        log.debug("%s: trigger %r -> %r", image_path.name, doc.trigger, trigger)

    result = caption_pieces(plan, image_path, reuse, should_stop, on_stage)
    made = {piece: piece_data(plan, result, piece) for piece in result.new}
    # redo: a plan piece that failed this time is gone, not left stale
    dropped = [p for p in plan.piece_ids if p not in result.new] if mode == "redo" else []

    def save(issue: Optional[str]) -> xtag.CaptionDoc:
        """This run's changes applied to the json as it is NOW, not as it
        was read above: a Review save while the image was being captioned
        (minutes with a slow model) keeps its edits - only the pieces made
        here (and the trigger, if this run changes it) replace them."""
        current = xtag.read(image_path) or xtag.CaptionDoc()
        if trigger_changed:
            current.trigger = trigger
        for piece, data in made.items():
            current.pieces[piece] = data  # a redone piece keeps its place in the json
        for piece in dropped:
            current.pieces.pop(piece, None)
        if issue is not None:
            current.issue = issue
        xtag.write(image_path, current)
        return current

    try:
        if result.errors:
            save("\n".join(result.errors))
            log.warning("Not writing %s: %s", txt_path.name, "; ".join(result.errors))
            return FileResult("failed", result)
        if result.interrupted:
            if mode == "missing" and result.new:
                save(None)
            log.debug("%s: interrupted - json %s", image_path.name,
                      "written with the pieces made so far" if mode == "missing" and result.new else "left as it was")
            return FileResult("interrupted", result)

        doc = save("")
        text = render_doc(cfg, plan.registry, doc.texts(), doc.trigger)
        write_caption(txt_path, text)
    except (OSError, xtag.XtagError) as exc:
        # A read-only or locked file, a json broken meanwhile: this image
        # fails, the batch goes on.
        log.warning("%s: couldn't write the caption files: %s", image_path.name, exc)
        result.errors.append(f"couldn't write the caption files: {exc}")
        return FileResult("failed", result)
    # The callers (Batch, Review's Recaption) log the result at INFO.
    log.debug("%s: %s (%s)", image_path.name, f"wrote {txt_path.name}" if text else f"{EMPTY_RESULT} - no {txt_path.name}",
              ", ".join(result.new) or "re-rendered")
    return FileResult("done", result, text=text)
