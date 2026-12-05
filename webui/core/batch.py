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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .backend import CaptionOutput
from .pipeline import Plan, process_file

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
    log.info("Starting batch: %d image(s) in %s (mode=%s)", total, directory, mode)
    if conflicts:
        log.warning("Skipping %d image(s) that share a name with another: %s",
                    len(conflicts), ", ".join(p.name for p in sorted(conflicts)))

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
        r = process_file(plan, image_path, trigger_word, mode, should_stop, stage_cb)
        if r.status == "done":
            result.done += 1
            detail = "; ".join(f"{piece}: {out.note}" for piece, out in r.image.outputs.items() if out.note)
        elif r.status == "skipped":
            result.skipped += 1
            detail = r.reason
        elif r.status == "failed":
            result.failed += 1
            detail = "; ".join(r.image.errors)
            result.errors.append((image_path, detail))
        else:  # interrupted
            result.aborted = True
            detail = "interrupted"
        if progress_cb:
            progress_cb(i, total, image_path, r.status, r.text, detail, r.image.outputs)
        if r.status == "interrupted":
            log.info("Batch stopped during %s", image_path.name)
            break

    log.info(
        "Batch %s: %d captioned, %d skipped, %d failed",
        "stopped" if result.aborted else "complete", result.done, result.skipped, result.failed,
    )
    return result
