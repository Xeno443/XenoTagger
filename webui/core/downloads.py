"""Streaming file download - fetches one model file (a curated GGUF, Hydra's
weights, ...) into webui/models/<folder>/. Driven by the GUI's queue
(ui/downloads_queue.py) and by the backends' CLI installers; this module
itself stays Gradio-free, like the rest of core/ - it just does the
actual transfer.

Streams to a "<name>.gguf.part" sibling file, renaming to the real name
only once the transfer completes fully - so a scan_all() pass during an
in-flight download never sees (and tries to GGUF-parse) a half-written
file; scan_all() only ever looks at *.gguf. The .part file is removed on
any non-success exit (abort or error) - no resumability is implemented,
so there is no reason to leave partial multi-GB debris lying around; the
next attempt just starts over.

should_abort() is polled once per downloaded chunk, mirroring how
batch.py's run_batch() polls its own should_stop between images - a
best-effort, "notices within one unit of work" cancellation, not an
instant kill.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import requests

log = logging.getLogger(__name__)

# Small enough that should_abort() is checked often even on a fast link,
# large enough not to add real per-chunk overhead on a multi-GB transfer.
CHUNK_SIZE = 1024 * 1024

REQUEST_TIMEOUT = 30  # seconds of silence (connect or between chunks), not a total-transfer cap


def format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


@dataclass
class DownloadItem:
    url: str
    dest_path: Path
    label: str  # shown in the queue status text, e.g. "gemma-4-12b-it-Q4_K_M"
    size_bytes: int
    # Which backend it's for, shown before the label in the GUI queue's
    # status text (set by the Models tab, not the backend).
    source: str = ""
    # Runs on the finished file (dest_path) right after the rename, still
    # inside download_one - e.g. converting weights to a smaller format.
    # An exception from it propagates like a failed download, but the
    # downloaded file stays in place - the next download_one of the item
    # then skips the transfer and only reruns this step.
    after_download: Optional[Callable[[Path], None]] = None


def download_one(
    item: DownloadItem,
    should_abort: Callable[[], bool],
    on_progress: Optional[Callable[[int], None]] = None,
) -> bool:
    """Streams item.url to item.dest_path. Leaves either a complete file
    at dest_path or nothing at all - never a partial one - so a later
    scan can't mistake an interrupted download for a real, usable file.

    Returns True if the file was actually completed and renamed into
    place, False if should_abort() cut it short - lets the caller
    (ui/downloads_queue.py's worker) know whether to trigger a Models-tab
    refresh, without it having to duplicate the abort-vs-done distinction
    made here.

    on_progress, if given, is called after every chunk write with the
    cumulative byte count written so far - the UI side turns
    that into a percentage/speed display; this module has no opinion on
    how it's shown, only that it's a running total, not a delta."""
    if item.dest_path.exists():
        # Only a complete transfer is ever renamed to dest_path, so this is
        # one whose after_download step failed (or was cut off) last time -
        # e.g. Furrence2's fp32 file left over by a failed fp16 conversion.
        # Retry just the step instead of downloading it again.
        log.info("Already downloaded, skipping the transfer: %s", item.dest_path)
        if on_progress:
            on_progress(item.size_bytes)
        if item.after_download is not None:
            log.info("Running post-download step for %s", item.label)
            item.after_download(item.dest_path)
        return True

    item.dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = item.dest_path.with_name(item.dest_path.name + ".part")
    log.info("Downloading %s -> %s", item.label, item.dest_path)

    try:
        written = 0
        with requests.get(item.url, stream=True, timeout=REQUEST_TIMEOUT) as resp:
            resp.raise_for_status()
            with open(part_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                    if should_abort():
                        log.info("Download aborted: %s", item.label)
                        return False
                    if chunk:
                        f.write(chunk)
                        written += len(chunk)
                        if on_progress:
                            on_progress(written)
        part_path.replace(item.dest_path)
        log.info("Download complete: %s", item.dest_path)
        if item.after_download is not None:
            log.info("Running post-download step for %s", item.label)
            item.after_download(item.dest_path)
        return True
    finally:
        # No-op if the rename above already moved it away (the success
        # path) - only actually deletes anything on an early return
        # (abort) or an exception propagating out of the try block.
        part_path.unlink(missing_ok=True)
