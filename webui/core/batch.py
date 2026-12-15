"""Directory batch-captioning on the caption pipeline (core.pipeline),
shared verbatim by the GUI's Batch tab and the CLI - there is no separate
CLI implementation of this loop.

Stateless like the rest of the pipeline: the only "state" is what's on
disk next to each image (<stem>.xtag.json, <stem>.txt), derived fresh on
every run - see core.pipeline.process_file for which images get skipped,
filled in or captioned in each mode. find_images/name_conflicts are
also Review's (core.review).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import pipeline
from .backend import CaptionOutput
from .pipeline import ImageResult, Plan, process_file

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# (index, total, image_path, status, caption_text, detail, outputs). status
# is core.pipeline.FileResult's ("done", "skipped", "failed",
# "interrupted") or "conflict" (shares its caption files with another
# image, see run_batch). caption_text is the rendered caption on "done",
# else None. detail is a one-line reason/summary (errors, skip reason,
# piece notes). outputs: piece -> CaptionOutput made for this image (any
# status; empty if nothing ran) - the Batch tab's tok/s comes from it.
ProgressCallback = Callable[[int, int, Path, str, Optional[str], str, dict[str, CaptionOutput]], None]


@dataclass
class BatchResult:
    done: int = 0
    skipped: int = 0
    failed: int = 0
    aborted: bool = False
    # Images skipped because another image has the same name with a
    # different extension (wolf.png + wolf.jpg would share wolf.txt and
    # wolf.xtag.json).
    conflicts: list[Path] = field(default_factory=list)
    errors: list[tuple[Path, str]] = field(default_factory=list)
    # Skipped because they have a wolf.txt that XenoTagger didn't make
    # (counted in skipped too) - Tools imports those.
    own_captions: int = 0


def find_images(directory: Path) -> list[Path]:
    return sorted(
        p for p in directory.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def name_conflicts(images: list[Path]) -> set[Path]:
    """Images whose stem (ignoring case - Windows file names do) isn't
    unique in the folder - they'd share wolf.txt and wolf.xtag.json, so
    Batch skips them and Review shows them read-only."""
    by_stem: dict[str, list[Path]] = {}
    for path in images:
        by_stem.setdefault(path.stem.lower(), []).append(path)
    return {p for group in by_stem.values() if len(group) > 1 for p in group}


def run_batch(
    plan: Plan,
    directory: Path,
    trigger_word: Optional[str] = None,
    mode: str = "missing",
    progress_cb: Optional[ProgressCallback] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    on_stage: Optional[Callable[[Path, str], None]] = None,
) -> BatchResult:
    """Runs process_file over every image in `directory` (mode: one of
    core.pipeline.MODES). should_stop is checked before each image and
    handed down (llama stops mid-caption); a stop ends the batch, keeping
    everything finished so far. on_stage gets (image_path, step label)
    before each model call."""
    images = find_images(Path(directory))
    conflicts = name_conflicts(images)
    result = BatchResult(conflicts=sorted(conflicts))
    total = len(images)
    log.info(
        "Starting batch: %d image(s) in %s, mode %s, trigger %s, pieces: %s", total, directory, mode,
        "(default)" if trigger_word is None else repr(trigger_word), ", ".join(plan.piece_ids),
    )
    if conflicts:
        log.warning("Skipping %d image(s) that share a name with another: %s",
                    len(conflicts), ", ".join(p.name for p in sorted(conflicts)))
    stats = _Stats(start=time.monotonic())

    for i, image_path in enumerate(images, start=1):
        if should_stop is not None and should_stop():
            result.aborted = True
            log.info("Batch stopped after %d/%d images", i - 1, total)
            break
        if image_path in conflicts:
            result.skipped += 1
            if progress_cb:
                progress_cb(i, total, image_path, "conflict", None,
                            "another image has the same name - rename one of them", {})
            continue

        stage_cb = (lambda s, _path=image_path: on_stage(_path, s)) if on_stage else None
        try:
            r = process_file(plan, image_path, trigger_word, mode, should_stop, stage_cb)
        except Exception as exc:  # noqa: BLE001 - one image never ends the batch
            log.exception("%s failed unexpectedly", image_path.name)
            r = pipeline.FileResult("failed", pipeline.ImageResult({}, errors=[pipeline.unexpected(exc)]))
        if r.status == "done":
            result.done += 1
            detail = "; ".join(f"{piece}: {out.note}" for piece, out in r.image.outputs.items() if out.note)
        elif r.status == "skipped":
            result.skipped += 1
            result.own_captions += r.reason == pipeline.OWN_CAPTION_REASON
            detail = r.reason
        elif r.status == "failed":
            result.failed += 1
            detail = "; ".join(r.image.errors)
            result.errors.append((image_path, detail))
        else:  # interrupted
            result.aborted = True
            detail = "interrupted"
        stats.add(r.image)
        if r.status != "skipped":
            summary = pipeline.timing_summary(r.image)
            empty = f" ({pipeline.EMPTY_RESULT} - no .txt)" if r.status == "done" and not r.text else ""
            log.info("[%d/%d] %s: %s%s%s%s", i, total, image_path.name, r.status, empty,
                     f" in {summary}" if summary else "", stats.eta(total - i))
        if progress_cb:
            progress_cb(i, total, image_path, r.status, r.text, detail, r.image.outputs)
        if r.status == "interrupted":
            log.info("Batch stopped during %s", image_path.name)
            break

    log.info(
        "Batch %s: %d captioned, %d skipped, %d failed in %s%s",
        "stopped" if result.aborted else "complete", result.done, result.skipped, result.failed,
        _duration(time.monotonic() - stats.start),
        f" ({result.own_captions} skipped with their own caption file)" if result.own_captions else "",
    )
    stats.log_averages()
    return result


def _duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60}s"
    return f"{seconds // 3600}h {seconds % 3600 // 60}m"


@dataclass
class _Stats:
    """Averages over the images a model actually ran on (skipped ones
    took no model time) - for the log."""
    start: float
    images: int = 0
    seconds: float = 0.0  # model time of those images
    # piece -> [steps, seconds, captions with token counts, tokens,
    # generation seconds]. Steps and seconds include failed steps; tokens
    # only come with a kept caption. Generation time is tokens / tok/s,
    # like the Batch tab's avg tok/s, so long captions weigh more.
    pieces: dict[str, list] = field(default_factory=dict)

    def add(self, image: ImageResult) -> None:
        if not image.seconds:
            return
        self.images += 1
        self.seconds += sum(image.seconds.values())
        for piece, seconds in image.seconds.items():
            s = self.pieces.setdefault(piece, [0, 0.0, 0, 0, 0.0])
            s[0] += 1
            s[1] += seconds
            out = image.outputs.get(piece)
            if out is not None and out.tokens and out.tokens_per_second:
                s[2] += 1
                s[3] += out.tokens
                s[4] += out.tokens / out.tokens_per_second

    def eta(self, remaining: int) -> str:
        """' · ETA 12m 3s' from the wall time so far - "" until there's one."""
        if not self.images or not remaining:
            return ""
        per_image = (time.monotonic() - self.start) / self.images
        return f" · ETA {_duration(per_image * remaining)}"

    def log_averages(self) -> None:
        if not self.images:
            return
        log.info("Batch averages over %d image(s) a model ran on: %.1fs per image", self.images,
                 self.seconds / self.images)
        for piece, (steps, seconds, counted, tokens, gen_seconds) in self.pieces.items():
            line = f"  {piece}: {seconds / steps:.1f}s ({steps} step(s))"
            if gen_seconds:
                line += f", {tokens / counted:.0f} tokens, {tokens / gen_seconds:.1f} tok/s (over {counted} kept caption(s))"
            log.info("%s", line)
