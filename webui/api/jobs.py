"""Caption jobs started through the API, under ui.operation's lock - the
same one-job-at-a-time gate the UI's Run buttons use.

  - caption_image: one image (a path or uploaded bytes) through the started
    pipeline, nothing written - the Single tab's Caption. Blocks until done.
  - caption_file: one image on disk through pipeline.process_file - the
    Review tab's Recaption (mode "redo"), or "missing". Blocks until done.
  - start_batch: a folder through core.batch.run_batch in a background
    thread - returns at once; batch_state() is its progress and, after it
    ends, its result (kept until the next batch starts).

Interrupt (interrupt()) works like the tabs' button: first call soft,
second stops the pipeline. Every job also stops when a pipeline backend
crashes (checked every few seconds, like the CLI - no browser needs to be
open for it).
"""

from __future__ import annotations

import logging
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from core import pipeline, review, xtag
from core.batch import IMAGE_EXTENSIONS, find_images, name_conflicts, run_batch
from ui import pipeline_status
from ui.operation import (
    current_operation, operation_end, operation_interrupt_click, operation_lock, operation_set_label,
    operation_should_stop, operation_try_start,
)

log = logging.getLogger("app.api")

TYPED_MODEL = "typed in"  # a tag piece's "model" when its tags came with the request (as in Single)
CRASH_CHECK_SECONDS = 5.0
# Caption files are written next to the image - only image types Batch and
# Review list (a .txt passed as the image would become its own caption).
NOT_AN_IMAGE = "{name} isn't an image Batch or Review would use (" + ", ".join(sorted(IMAGE_EXTENSIONS)) + ")."


class JobError(Exception):
    """A request that can't run: status is the HTTP status for it."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _stopper(kind: str):
    """should_stop for a job of `kind`: Interrupt, or a crashed backend
    (pipeline.not_ready makes a health request - asked every few seconds)."""
    check = {"at": 0.0, "crashed": False}

    def should_stop() -> bool:
        if operation_should_stop(kind):
            return True
        now = time.monotonic()
        if now - check["at"] > CRASH_CHECK_SECONDS:
            check.update(at=now, crashed=bool(pipeline.not_ready()))
        return check["crashed"]
    return should_stop


def _running_plan() -> pipeline.Plan:
    plan = pipeline.running_plan()
    if plan is None:
        raise JobError(409, "The pipeline isn't started - POST /xtapi/v1/pipeline/start first.")
    if crashed := pipeline.not_ready():
        raise JobError(409, f"{', '.join(crashed)} stopped unexpectedly - restart the pipeline.")
    return plan


def busy(blocked: str) -> str:
    """operation_blocked_by's message (written for the UI) for an API caller."""
    return f"{blocked} (Or POST /xtapi/v1/interrupt.)"


def _start(kind: str, label: str) -> None:
    if blocked := operation_try_start(kind, label):
        raise JobError(409, busy(blocked))


# ------------------------------------------------------------------ single image

@dataclass
class ImageOutcome:
    status: str  # "done", "failed" (some step failed - what worked is in pieces), "interrupted"
    pieces: dict[str, dict]  # piece id -> caption json entry (text, made, model, ...), in piece_order
    text: str  # wolf.txt as the pipeline's Output settings render the pieces
    errors: list[str]
    seconds: float


def caption_image(image: Path | bytes, tags: Optional[str], trigger: str) -> ImageOutcome:
    """The Single tab's Caption: tags given -> used, the tagger doesn't run;
    not given -> the tagger makes them, or with no tagger running the call
    is refused when a step needs tags."""
    plan = _running_plan()
    names = pipeline.text_to_tags(tags or "")
    if plan.tags_from_json and not names:
        raise JobError(400, f"Send tags - {plan.tag_backend.label} isn't set to Run, so it doesn't make them.")
    typed = None
    if names and plan.tag_backend is not None:
        typed = {"text": pipeline.tags_to_text(names), "made": "", "model": TYPED_MODEL}
    _start("single", "Single-image captioning (API)")
    tmp: Optional[Path] = None
    try:
        if isinstance(image, bytes):
            # Backends read files; an upload is a temp copy, as in the Single tab.
            with tempfile.NamedTemporaryFile(prefix="xtapi-", suffix=".png", delete=False) as f:
                f.write(image)
                tmp = Path(f.name)
        source = tmp or image
        log.debug("API: caption %s%s", "upload" if tmp else source, " (tags sent)" if typed else "")
        if typed:
            typed["made"] = xtag.made_stamp()
        existing = {plan.tag_backend.id: typed["text"]} if typed else {}
        start = time.monotonic()
        result = pipeline.caption_pieces(plan, source, existing, should_stop=_stopper("single"))
        seconds = time.monotonic() - start
        interrupted = result.interrupted or operation_should_stop("single")
    finally:
        operation_end()
        if tmp is not None:
            tmp.unlink(missing_ok=True)

    made_ids = result.new + ([plan.tag_backend.id] if typed else [])
    order = pipeline.piece_order(plan.cfg, plan.registry, made_ids)
    pieces = {p: (typed if typed and p == plan.tag_backend.id else pipeline.piece_data(plan, result, p))
              for p in order}
    text = pipeline.render_doc(plan.cfg, plan.registry, {p: d["text"] for p, d in pieces.items()}, trigger)
    status = "interrupted" if interrupted else ("failed" if result.errors else "done")
    summary = pipeline.timing_summary(result)
    log.info("API: caption %s after %.1fs%s", status, seconds, f" - {summary}" if summary else "")
    return ImageOutcome(status, pieces, text, list(result.errors), round(seconds, 2))


@dataclass
class FileOutcome:
    status: str  # pipeline.FileResult's: "done", "skipped", "failed", "interrupted"
    text: Optional[str]  # the rendered wolf.txt when done ("" = Empty result, no wolf.txt)
    new: list[str]  # pieces made this time
    errors: list[str]
    reason: str  # why skipped
    seconds: float


def caption_file(image_path: Path, mode: str, trigger_word: Optional[str]) -> FileOutcome:
    """Review's Recaption (mode "redo"; trigger_word None = keep the
    image's) or "missing". Name-sharing images, own captions and unreadable
    jsons are refused, with Review's reason."""
    if mode not in pipeline.MODES:
        raise JobError(400, f"mode must be one of {', '.join(pipeline.MODES)}.")
    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise JobError(400, NOT_AN_IMAGE.format(name=image_path.name))
    if not image_path.is_file():
        raise JobError(404, f"No such image: {image_path}")
    if image_path in name_conflicts(find_images(image_path.parent)):
        raise JobError(409, review.CONFLICT_MESSAGE)  # as Review's Recaption
    why_not, saved_trigger = review.recaption_check(image_path)
    if why_not:
        raise JobError(409, why_not)
    plan = _running_plan()
    if trigger_word is None:
        trigger_word = saved_trigger  # None (no json yet) = the config's default
    _start("review", f"Recaptioning {image_path.name} (API)")
    try:
        log.debug("API: caption file %s (mode %s)", image_path, mode)
        start = time.monotonic()
        r = pipeline.process_file(plan, image_path, trigger_word, mode, _stopper("review"))
        seconds = time.monotonic() - start
    finally:
        operation_end()
    summary = pipeline.timing_summary(r.image)
    log.info("API: %s %s%s", image_path.name, r.status, f" in {summary}" if summary else "")
    return FileOutcome(r.status, r.text, list(r.image.new), list(r.image.errors), r.reason, round(seconds, 2))


# ------------------------------------------------------------------ batch

@dataclass
class BatchJob:
    directory: str
    mode: str
    trigger_word: Optional[str]
    total: int
    state: str = "running"  # "running", "done", "stopped" (interrupted/crash), "error"
    started: float = field(default_factory=time.time)
    finished: Optional[float] = None
    processed: int = 0
    current: str = ""  # image being worked on
    stage: str = ""  # its current step
    done: int = 0
    skipped: int = 0
    failed: int = 0
    own_captions: int = 0
    conflicts: list[str] = field(default_factory=list)
    message: str = ""  # the summary when it ended, or the error
    results: list[dict] = field(default_factory=list)  # per image, in order


_batch_lock = threading.Lock()
_batch: Optional[BatchJob] = None


def batch_state(since: int = 0) -> Optional[dict]:
    """The current or last batch as plain data; results from index `since`
    on (a poller passes how many it already has)."""
    with _batch_lock:
        if _batch is None:
            return None
        data = dict(_batch.__dict__)
        data["results"] = list(_batch.results[since:])
        data["conflicts"] = list(_batch.conflicts)
        return data


def start_batch(directory: Path, mode: str, trigger_word: Optional[str]) -> dict:
    """trigger_word None = the saved default (like the CLI); "" = keep each
    image's (missing) or remove it (redo)."""
    global _batch
    if mode not in pipeline.MODES:
        raise JobError(400, f"mode must be one of {', '.join(pipeline.MODES)}.")
    if not directory.is_dir():
        raise JobError(404, f"Not a directory: {directory}")
    plan = _running_plan()
    images = find_images(directory)
    if not images:
        raise JobError(400, f"No images found in {directory}.")
    total = len(images)
    _start("batch", f"Batch captioning (API) 0/{total}")
    job = BatchJob(str(directory), mode, trigger_word, total)
    with _batch_lock:
        _batch = job
    log.debug("API: batch %s (mode %s, %d images)", directory, mode, total)

    def progress_cb(i, total_, path, status, text, detail, outputs):
        with _batch_lock:
            job.processed, job.current, job.stage = i, path.name, ""
            job.results.append({"index": i, "image": path.name, "status": status, "text": text, "detail": detail})
        operation_set_label(f"Batch captioning (API) {i}/{total_}")

    def on_stage(path: Path, stage: str) -> None:
        with _batch_lock:
            job.current, job.stage = path.name, stage

    def worker():
        start = time.monotonic()
        try:
            r = run_batch(plan, directory, trigger_word=trigger_word, mode=mode,
                          progress_cb=progress_cb, should_stop=_stopper("batch"), on_stage=on_stage)
            crashed = pipeline.not_ready()
            verb = (f"Stopped ({', '.join(crashed)} stopped unexpectedly)" if crashed
                    else "Stopped" if r.aborted else "Done")
            with _batch_lock:
                job.state = "stopped" if (r.aborted or crashed) else "done"
                job.done, job.skipped, job.failed = r.done, r.skipped, r.failed
                job.own_captions, job.conflicts = r.own_captions, [p.name for p in r.conflicts]
                job.message = (f"{verb}: {r.done} captioned, {r.skipped} skipped, {r.failed} failed "
                               f"in {time.monotonic() - start:.0f}s")
        except Exception as exc:  # noqa: BLE001 - report it, don't kill the thread silently
            log.exception("API batch failed")
            with _batch_lock:
                job.state, job.message = "error", f"Unexpected error: {exc}"
        finally:
            with _batch_lock:
                job.finished, job.current, job.stage = time.time(), "", ""
            operation_end()
            pipeline_status.refresh()
            log.info("API: batch %s - %s", job.state, job.message)

    threading.Thread(target=worker, daemon=True, name="api-batch").start()
    return batch_state()


# ------------------------------------------------------------------ interrupt

def interrupt() -> str:
    """Like the running job's Interrupt button: "stopping" (soft), then
    "aborting" (stops the pipeline). "idle" when nothing runs; a Tools run
    can't be interrupted ("tools")."""
    with operation_lock:
        op = current_operation()
        kind = op.kind if op else None
    if kind is None:
        return "idle"
    if kind == "tools":
        return "tools"
    outcome = operation_interrupt_click(kind)
    if outcome == "aborting":
        pipeline_status.refresh()
    return outcome
