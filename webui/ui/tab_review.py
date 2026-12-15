"""Review tab - browse a folder's images and edit their captions: a
trigger box and one box per piece of the image's caption json, or one
wolf.txt box for an image without one. core.review does the file work;
this is only its page.

State (gr.State, per browser tab):
  - items_state: list[core.review.ReviewItem], the scanned folder.
  - index_state: the shown image's index, -1 if none.
  - loaded_state: core.review.Loaded of the shown image - the baseline
    unsaved changes are measured against.
  - shown_state: what the boxes show when (re-)rendered - {"texts": {box
    key: text}, "deleted": [box keys]}. Box keys: piece ids, TRIGGER,
    core.review.OWN_BOX. Written only by actions (load, Delete/Restore,
    Save), never while typing.
  - version_state: the boxes' gr.render trigger - a fresh value re-renders
    them.
  - pending_state: the move (←/→, table, Scan, Clear, Send to Review)
    waiting on the unsaved-changes bar, None when it's hidden.

Moving away from unsaved changes: with "Save when moving" on they're
saved first (a failed save stays on the image); otherwise the Save/
Recaption row turns into "Unsaved changes in wolf.png. [Save] [Cancel]
[Ignore]" - save then move / stay / move without saving.

The boxes' values are never copied into a State on .change: Gradio fires
.change when a re-render sets a box's value too, and those events raced
the render that replaced them (stale values recorded as edits, a piece
deleted on the next Save). Instead every action that needs the boxes
(Save, ←/→, table, Scan, Clear, Browse, Delete/Restore, Batch's "Send to
Review") is wired inside the render with the boxes as inputs, so it reads
what's in them at click time; the preview listens to .input/.blur, which a
re-render doesn't fire. The render runs on page load (ctx.on_load bumps
version_state) so those listeners exist before the first Scan.

A move answers first (infotext, image, states) and the boxes re-render
after it, as a second event - seconds later with big images. Meanwhile
the old boxes and their listeners are still there, so every action on
the boxes locks them first (queue=False) and always ends in a re-render
(staying on the image too, with what's typed - _handlers' settle), which
unlocks them. Backstop: Loaded.path - a listener whose boxes belong to
another image than the shown one refuses ("Still loading").

gr.render rules from CLAUDE.md: only version_state triggers it,
interactive=True explicitly, concurrency_limit=1. The hydra box keeps
elem_id "review_tags_box" for static/tag_autocomplete.js (its
MutationObserver re-attaches after a re-render).

Recaption (enabled while the pipeline is usable, like Single/Batch):
pipeline.process_file on the shown image as the "review" operation, with
Interrupt - mode "redo" (the pipeline's pieces remade, the others and the
saved trigger kept; unsaved edits aren't saved first). A hand-written
wolf.txt or an unreadable json isn't recaptioned - the infotext says why
(core.review.recaption_check). It runs outside the render; a .then inside
the render then reloads the image, keeping what's in the boxes of pieces
it didn't remake. While it runs, nav/Save are disabled (run_controls) and
Delete/Restore do nothing (a re-render would drop that .then).
"""

from __future__ import annotations

import itertools
import logging
import queue
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import gradio as gr
import pandas as pd
from PIL import Image as PILImage

from backends import BACKENDS
from core import config as config_mod
from core import pipeline, review
from core.review import Loaded, ReviewItem
from ui import pipeline_status, state
from ui.context import BuildContext
from ui.dialogs import browse_directory_ui
from ui.operation import (
    COL_HIDDEN, COL_SHOWN, INTERRUPT_RESET, current_operation, interrupt_button_ui, operation_blocked_by,
    operation_end, operation_lock, operation_should_stop, operation_start,
)
from ui.operation import run_controls_update as run_controls_update_for

log = logging.getLogger("app")  # fixed name, see app.py

_versions = itertools.count(1)  # fresh values for version_state / scan_request_state
TRIGGER = "\ttrigger"  # the trigger box's key - can't collide with a piece id
_TAGGERS = {b.id for b in BACKENDS if b.role == "tagger"}
_EMPTY_SHOWN = {"texts": {}, "deleted": []}
_VIEW_LEN = 9  # len(view_outputs)


# ------------------------------------------------------------------ helpers

def _piece_ids() -> list[str]:
    """What an image needs for the saved pipeline settings - for "Missing
    pieces" (the tags too when they come only from the json)."""
    return pipeline.make_plan(state.current_cfg, BACKENDS).required_pieces


_NAME_MAX = 60  # longer file names are shortened in the table (the infotext has the full name)


def _short_name(name: str) -> str:
    """'a_very_long_name...end_of_it.png' - the start and the end (with the
    extension) stay readable, "..." shows that something's left out."""
    if len(name) <= _NAME_MAX:
        return name
    tail = 16
    return name[:_NAME_MAX - tail - 3] + "..." + name[-tail:]


def _status_table(items: list[ReviewItem], current_index: int = -1):
    """The File/Status table, the shown image's row highlighted through a
    pandas Styler (gr.Dataframe accepts one; --table-row-focus is the
    theme's own hover color, so no custom CSS)."""
    df = pd.DataFrame([[_short_name(item.path.name), item.status] for item in items], columns=["File", "Status"])
    if not (0 <= current_index < len(df)):
        return df
    return df.style.apply(
        lambda row: (
            ["background-color: var(--table-row-focus)"] * len(row)
            if row.name == current_index else [""] * len(row)
        ),
        axis=1,
    )


def _open_image(path: Path):
    # gr.Image won't serve a file outside CWD/temp - hand it image data.
    try:
        with PILImage.open(path) as img:
            return img.copy()
    except OSError as exc:
        log.warning("Review: could not load image %s: %s", path, exc)
        return None


def _initial_shown(loaded: Loaded) -> dict:
    if loaded.kind == "json":
        texts = {TRIGGER: loaded.trigger or ""}
        texts.update({p: d["text"] for p, d in loaded.pieces.items()})
        return {"texts": texts, "deleted": []}
    return {"texts": {review.OWN_BOX: loaded.text}, "deleted": []}


def _shown_texts(shown: dict) -> dict[str, Optional[str]]:
    """shown_state's texts with deleted boxes as None."""
    return {k: (None if k in shown["deleted"] else t) for k, t in shown["texts"].items()}


def _split(texts: dict[str, Optional[str]]) -> tuple[Optional[str], dict[str, Optional[str]]]:
    """Box texts -> (trigger, pieces/own text) as core.review takes them."""
    texts = dict(texts)
    return texts.pop(TRIGGER, None), texts


def _preview(loaded: Optional[Loaded], texts: dict[str, Optional[str]]) -> str:
    if loaded is None:
        return ""
    trigger, rest = _split(texts)
    return review.preview(state.current_cfg, BACKENDS, loaded, trigger, rest)


def _position_text(items: list[ReviewItem], index: int) -> str:
    if not items:
        return "No images found."
    if not (0 <= index < len(items)):
        return f"{len(items)} image(s) found."
    item = items[index]
    return f"{index + 1}/{len(items)} - {item.path.name} ({item.status})"


def _view(items: list[ReviewItem], index: int, note: str = "") -> tuple:
    """Every output of view_outputs for showing items[index] fresh from
    disk (nothing if index is out of range). note goes in front of the
    infotext."""
    if not items or not (0 <= index < len(items)):
        info = " - ".join(t for t in (note, _position_text(items, -1)) if t)
        return (
            info, items, -1, None, None, _EMPTY_SHOWN, next(_versions), gr.update(value="", visible=False),
            _status_table(items),
        )
    item = items[index]
    loaded = review.load(item.path, state.current_cfg, BACKENDS, item.conflict)
    shown = _initial_shown(loaded)
    parts = [note, _position_text(items, index)]
    if loaded.error:
        parts.append(loaded.error)
    if missing := review.missing(loaded, _piece_ids()):
        parts.append("Missing: " + ", ".join(missing))
    if loaded.issue:
        parts.append("Last run: " + "; ".join(loaded.issue.splitlines()))
    preview = _preview(loaded, _shown_texts(shown))
    if loaded.kind == "json" and not loaded.issue and loaded.pieces and not preview:
        parts.append(pipeline.EMPTY_RESULT)
    return (
        " - ".join(p for p in parts if p), items, index, _open_image(item.path),
        loaded, shown, next(_versions),
        # Only a json image has a wolf.txt to preview - an own caption's box is the file.
        gr.update(value=preview, visible=loaded.kind == "json"),
        _status_table(items, index),
    )


def _save(items, index, loaded: Loaded, texts) -> review.SaveResult:
    item = items[index]
    trigger, rest = _split(texts)
    result = review.save(item.path, state.current_cfg, BACKENDS, loaded, trigger, rest)
    item.status = review.item_status(item.path, _piece_ids(), item.conflict)
    if not result.ok:
        log.warning("Review: %s", result.message)
    return result


# ---- moving to another image (←/→, table, Scan, Clear, Send to Review)
#
# An action is a small dict kept in pending_state while the unsaved-changes
# bar asks what to do: {"go": index}, {"scan": directory} or {"clear": True}.
# Every action handler returns act_outputs: [review_dir, *view_outputs,
# pending_state, bar_row, bar_text, buttons_row].

_BAR_HIDDEN = (None, gr.update(visible=False), gr.update(), gr.update(visible=True))


def _perform(action: dict, items: list[ReviewItem], note: str = "") -> tuple:
    """(review_dir update, *view outputs) for carrying out `action`."""
    if "clear" in action:
        return ("", *_view([], -1, note))
    if "scan" in action:
        directory_str = action["scan"]
        directory = Path(directory_str) if directory_str else None
        if not directory or not directory.is_dir():
            log.warning("Review: not a directory: %s", directory_str)
            return (gr.update(), *_view([], -1, f"Not a directory: {directory_str}"))
        new_items = review.scan(directory, _piece_ids())
        log.info("Review: scanned %s - %d image(s)", directory, len(new_items))
        return (gr.update(), *_view(new_items, 0 if new_items else -1, note))
    if not items:
        return (gr.update(), *_view(items, -1, note))
    return (gr.update(), *_view(items, min(len(items) - 1, max(0, action["go"])), note))


def _stay(message: str, pending: Optional[dict], bar: bool, name: str = "") -> tuple:
    """act_outputs that keep the shown image (and its unsaved boxes)."""
    bar_updates = (
        (pending, gr.update(visible=True), f"Unsaved changes in {name}.", gr.update(visible=False))
        if bar else _BAR_HIDDEN
    )
    return (gr.update(), message, *(gr.update() for _ in range(_VIEW_LEN - 1)), *bar_updates)


def _attempt(action, items, index, loaded: Optional[Loaded], texts, save_on_move) -> tuple:
    """Carries out `action` unless the shown image has unsaved changes:
    then "Save when moving" saves first (staying if that fails), else the
    bar asks."""
    note = ""
    if loaded is not None and 0 <= index < len(items):
        trigger, rest = _split(texts)
        if review.is_dirty(loaded, trigger, rest):
            name = items[index].path.name
            if not save_on_move:
                return _stay(f"Unsaved changes in {name}.", action, True, name)
            result = _save(items, index, loaded, texts)
            if not result.ok:
                return _stay(result.message, None, False)
            note = result.message
    return (*_perform(action, items, note), *_BAR_HIDDEN)


def _bar_ignore_ui(pending, items):
    """The bar's Ignore: carry out the pending action, dropping the edits."""
    if not pending:
        return _stay("", None, False)
    return (*_perform(pending, items), *_BAR_HIDDEN)


def _bar_cancel_ui():
    """The bar's Cancel: stay on the image, edits kept."""
    return None, gr.update(visible=False), gr.update(), gr.update(visible=True)


def _save_on_move_ui(value: bool) -> None:
    with state.config_lock:
        state.current_cfg = config_mod.save(replace(state.current_cfg, review_save_on_move=bool(value)))
    log.info("Review: save when moving %s", "on" if value else "off")


def scan_request_value() -> int:
    """A fresh value for build()'s scan_request (Batch's "Send to Review")."""
    return next(_versions)


# ------------------------------------------------------------------ handlers
#
# Made per render by _handlers(): each closes over the shown image's
# Loaded, the rendered box keys and which of them are deleted, and takes
# the boxes' values as its last arguments.

_STILL_LOADING = "Still loading the image - try again in a moment."
_ACT_SHOWN = 6  # shown_state's slot in act_outputs (version_state follows it)
_VIEW_SHOWN = 5  # ... in view_outputs


def _handlers(loaded: Optional[Loaded], keys: list[str], shown: dict):
    deleted = set(shown["deleted"])

    def texts_of(values) -> dict[str, Optional[str]]:
        return {k: (None if k in deleted else v) for k, v in zip(keys, values)}

    def stale(items, index) -> bool:
        """These boxes belong to another image than the one shown: a move's
        re-render hasn't arrived yet and this render's listeners still run.
        Saving them would write this image's texts into the other's json."""
        return (loaded is not None and loaded.path is not None and 0 <= index < len(items)
                and items[index].path != loaded.path)

    def settle(out: tuple, shown_slot: int, values) -> tuple:
        """An action that stays on the image re-renders the boxes anyway,
        with what's in them now: build() locks them on every action and the
        re-render is what unlocks them."""
        out = list(out)
        if not isinstance(out[shown_slot + 1], int):  # no fresh version_state = no re-render yet
            texts = dict(shown["texts"])  # a deleted box keeps its text for Restore
            texts.update({k: v for k, v in zip(keys, values) if k not in deleted})
            out[shown_slot] = {"texts": texts, "deleted": sorted(deleted)}
            out[shown_slot + 1] = next(_versions)
        return tuple(out)

    def attempt(action, items, index, save_on_move, values):
        if stale(items, index):  # the pending re-render unlocks the boxes
            return _stay(_STILL_LOADING, None, False)
        return settle(_attempt(action, items, index, loaded, texts_of(values), save_on_move), _ACT_SHOWN, values)

    def scan(directory_str, items, index, save_on_move, *values):
        return attempt({"scan": directory_str}, items, index, save_on_move, values)

    def clear(items, index, save_on_move, *values):
        """Back to the just-opened state (directory field included)."""
        return attempt({"clear": True}, items, index, save_on_move, values)

    def go(step):
        def move(items, index, save_on_move, *values):
            return attempt({"go": index + step}, items, index, save_on_move, values)
        return move

    # evt first: Gradio injects SelectData into a positional parameter
    # (after *values it would be keyword-only, never filled).
    def select(evt: gr.SelectData, items, index, save_on_move, *values):
        if _recaptioning():  # the table can't be disabled (see _REVIEW_NAV_BUSY)
            # No re-render now - it would drop Recaption's .then; after_recaption re-renders.
            return _stay(gr.update(), None, False)
        row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        return attempt({"go": row}, items, index, save_on_move, values)

    def save(items, index, *values):
        nothing = tuple(gr.update() for _ in range(_VIEW_LEN))
        if _recaptioning():  # Save is disabled then; no re-render (see select)
            return nothing
        if stale(items, index):
            return (_STILL_LOADING, *nothing[1:])
        if loaded is None or not (0 <= index < len(items)):
            return settle(nothing, _VIEW_SHOWN, values)
        return _view(items, index, _save(items, index, loaded, texts_of(values)).message)

    def after_recaption(result, items, index, *values):
        """Reloads the image after a Recaption: the remade pieces from disk,
        every other box keeps what's in it now (unsaved edits too)."""
        if not result or not (0 <= index < len(items)):
            # Still re-rendered: a table click during the Recaption locked the boxes.
            return settle(tuple(gr.update() for _ in range(_VIEW_LEN)), _VIEW_SHOWN, values)
        item = items[index]
        item.status = review.item_status(item.path, _piece_ids(), item.conflict)
        out = list(_view(items, index, result["message"]))
        new_loaded, new_shown = out[4], out[5]
        if loaded is not None and loaded.kind == "json" and new_loaded.kind == "json":
            current = dict(zip(keys, values))
            for key in keys:
                if key in result["new"] or key not in new_shown["texts"]:
                    continue
                if key in deleted:
                    new_shown["deleted"].append(key)
                    new_shown["texts"][key] = shown["texts"].get(key, "")
                else:
                    new_shown["texts"][key] = current[key]
            out[7] = gr.update(value=_preview(new_loaded, _shown_texts(new_shown)), visible=True)
        return tuple(out)

    def bar_save(pending, items, index, *values):
        """The bar's Save: save, then carry out the pending action."""
        if stale(items, index):
            return _stay(_STILL_LOADING, None, False)
        if loaded is None or not (0 <= index < len(items)) or not pending:
            return settle(_stay("", None, False), _ACT_SHOWN, values)
        result = _save(items, index, loaded, texts_of(values))
        if not result.ok:
            return settle(_stay(result.message, pending, True, items[index].path.name), _ACT_SHOWN, values)
        return (*_perform(pending, items, result.message), *_BAR_HIDDEN)

    def toggle(key):
        def flip(*values):
            if _recaptioning():
                return gr.update(), gr.update(), gr.update()
            # Every box keeps its current text; a deleted box keeps the
            # text it had when deleted (in shown), for Restore.
            texts = dict(shown["texts"])
            texts.update({k: v for k, v in zip(keys, values) if k not in deleted})
            now_deleted = deleted ^ {key}
            new_shown = {"texts": texts, "deleted": sorted(now_deleted)}
            return new_shown, next(_versions), _preview(loaded, _shown_texts(new_shown))
        return flip

    def preview(*values):
        return _preview(loaded, texts_of(values))

    return SimpleNamespace(
        scan=scan, clear=clear, prev=go(-1), next=go(1), select=select, save=save, bar_save=bar_save,
        toggle=toggle, preview=preview, after_recaption=after_recaption,
    )


# ------------------------------------------------------------------ Recaption

def _recaptioning() -> bool:
    with operation_lock:
        op = current_operation()
        return op is not None and op.kind == "review"


# recaption_ui's outputs after the first two (see build): run_controls.
_CONTROLS_NOOP = tuple(gr.update() for _ in range(12))


def recaption_ui(items, index):
    """Recaption's click. Outputs: infotext, recaption_result_state,
    *run_controls. recaption_result_state gets {"new", "message"} when the
    json changed (None otherwise) - the render's after_recaption .then
    reads it."""
    def out(info, result=None, controls=_CONTROLS_NOOP):
        return (info, result, *controls)

    if not (0 <= index < len(items)):
        yield out("No image shown.")
        return
    item = items[index]
    if item.conflict:
        yield out(review.CONFLICT_MESSAGE)
        return
    blocked = operation_blocked_by()
    if blocked:
        yield out(blocked)
        return
    plan = pipeline.running_plan()
    if plan is None:
        yield out("Start the pipeline first (Settings -> Pipeline).")
        return
    why_not, trigger = review.recaption_check(item.path)
    if why_not:
        log.info("Review: not recaptioned - %s", why_not)
        yield out(f"Not recaptioned: {why_not}")
        return

    operation_start("review", f"Recaptioning {item.path.name}")
    worker_started = False
    try:
        running = (gr.update(), COL_HIDDEN, COL_SHOWN, INTERRUPT_RESET, *_REVIEW_NAV_BUSY)
        idle = (gr.update(), COL_SHOWN, COL_HIDDEN, INTERRUPT_RESET, *_REVIEW_NAV_IDLE)
        yield out(f"Recaptioning {item.path.name}...", controls=running)

        q: "queue.Queue" = queue.Queue()
        holder: dict = {}

        def should_stop() -> bool:
            return operation_should_stop("review") or bool(pipeline_status.snapshot().not_ready)

        def worker():
            try:
                holder["result"] = pipeline.process_file(
                    plan, item.path, trigger, "redo", should_stop, lambda stage: q.put(stage),
                )
            except Exception as exc:  # noqa: BLE001 - surface to UI, don't crash app
                log.exception("Recaption failed")
                holder["error"] = str(exc)
            finally:
                operation_end()  # the worker's job, not the generator's - see tab_batch.run_batch_ui
            q.put(None)

        threading.Thread(target=worker, daemon=True).start()
        worker_started = True
        while (stage := q.get()) is not None:
            yield out(f"Recaptioning {item.path.name} - {stage}", controls=running)

        if "error" in holder:
            yield out(f"Recaption failed: {holder['error']}", controls=idle)
            return
        r = holder["result"]
        message = {
            "done": f"Recaptioned {item.path.name} ({', '.join(r.image.new) or 'nothing new'}).",
            "failed": "Recaption failed: " + "; ".join(r.image.errors),
            "interrupted": "Recaption interrupted - nothing changed.",
            "skipped": f"Not recaptioned: {r.reason}.",
        }[r.status]
        summary = pipeline.timing_summary(r.image)
        log.info("Review: %s%s", message, f" - {summary}" if summary else "")
        changed = r.status in ("done", "failed")
        result = {"new": r.image.new, "message": message} if changed else None
        yield out(message, result=result, controls=idle)
    finally:
        if not worker_started:
            operation_end()


def interrupt_review_ui():
    return interrupt_button_ui("review")


# ------------------------------------------------------------------ build

def build(ctx: BuildContext):
    with gr.Tab("Review", id="review") as review_tab:
        with gr.Row():
            review_dir = gr.Textbox(label="Directory of images", scale=4)
            with gr.Column(scale=1, min_width=120):
                review_browse_btn = gr.Button("Browse...")
                review_scan_btn = gr.Button("Scan")
                review_clear_btn = gr.Button("Clear")

        with gr.Row(equal_height=True):
            review_prev_btn = gr.Button("←", scale=1, min_width=60)
            review_image = gr.Image(
                label="Image", interactive=False, show_label=False, buttons=[], scale=8, height=480,
            )
            review_next_btn = gr.Button("→", scale=1, min_width=60)

        items_state = gr.State([])
        index_state = gr.State(-1)
        loaded_state = gr.State(None)
        shown_state = gr.State(_EMPTY_SHOWN)
        version_state = gr.State(0)
        scan_request_state = gr.State(0)

        # Built below the boxes; the render only uses these when it runs,
        # which is after build().
        late = SimpleNamespace()

        # concurrency_limit=1: two renders at once leave both renders'
        # listeners alive - doubled events.
        @gr.render(inputs=[loaded_state, shown_state], triggers=[version_state.change], concurrency_limit=1)
        def _boxes(loaded: Optional[Loaded], shown: dict):
            keys: list[str] = []
            boxes: list[gr.Textbox] = []
            toggles: list[tuple[str, gr.Button]] = []
            deleted = set(shown["deleted"])
            if loaded is not None and loaded.kind == "json":
                rows = [(TRIGGER, "trigger", "Trigger word")]
                rows += [(p, p, review.piece_label(p, d)) for p, d in loaded.pieces.items()]
                for key, name, label in rows:
                    gone = key in deleted
                    with gr.Row():
                        box = gr.Textbox(
                            value="" if gone else shown["texts"].get(key, ""),
                            label=f"{name} - deleted on Save" if gone else label,
                            lines=1 if key == TRIGGER else 2, max_lines=20, scale=8, interactive=not gone,
                            elem_id="review_tags_box" if key in _TAGGERS else None,
                        )
                        toggles.append((key, gr.Button("Restore" if gone else "Delete", scale=0, min_width=90)))
                    keys.append(key)
                    boxes.append(box)
            elif loaded is not None:
                own = loaded.kind == "own"
                boxes.append(gr.Textbox(
                    value=shown["texts"].get(review.OWN_BOX, ""),
                    label="Caption file (own caption)" if own else "Caption file (read-only)",
                    lines=3, max_lines=20, interactive=own,
                ))
                keys.append(review.OWN_BOX)

            h = _handlers(loaded, keys, shown)
            act = late.act_outputs
            nav = [items_state, index_state, late.save_on_move, *boxes]

            # Every action on the boxes locks them (and Delete/Restore) at
            # once, without the queue, then runs; each one ends in a
            # re-render, whose new boxes are unlocked. Without the lock, the
            # old boxes stayed editable for seconds after a move - typing
            # there was lost, a Save there hit the wrong image.
            lockable = [*boxes, *(button for _, button in toggles)]

            def lock(event):
                # One output takes the update itself - a list would become the box's value.
                locked = gr.update(interactive=False)
                return event(
                    (lambda: locked) if len(lockable) == 1 else (lambda: [locked] * len(lockable)),
                    None, lockable, queue=False, show_progress="hidden",
                )

            def wire(event, fn, inputs, outputs):
                if not lockable:
                    return event(fn, inputs, outputs)
                return lock(event).then(fn, inputs, outputs)

            for key, button in toggles:
                wire(button.click, h.toggle(key), boxes, [shown_state, version_state, late.preview])
            for box in boxes:
                # Not .change - a re-render fires that too (module docstring).
                box.input(h.preview, boxes, [late.preview], trigger_mode="always_last")
                box.blur(h.preview, boxes, [late.preview])
            wire(late.save_btn.click, h.save, [items_state, index_state, *boxes], late.view_outputs)
            wire(late.bar_save_btn.click, h.bar_save, [late.pending, items_state, index_state, *boxes], act)
            wire(review_scan_btn.click, h.scan, [review_dir, *nav], act)
            scan_request_state.change(h.scan, [review_dir, *nav], act)
            wire(review_browse_btn.click, browse_directory_ui, [review_dir], [review_dir]).then(
                h.scan, [review_dir, *nav], act,
            )
            wire(review_clear_btn.click, h.clear, nav, act)
            wire(review_prev_btn.click, h.prev, nav, act)
            wire(review_next_btn.click, h.next, nav, act)
            # Not chained, so h.select surely gets the click's SelectData as
            # the event's own handler. The lock is quick, the move loads an image.
            if lockable:
                lock(late.table.select)
            late.table.select(h.select, nav, act)
            late.recaption_btn.click(recaption_ui, [items_state, index_state], late.recaption_outputs).then(
                h.after_recaption, [late.recaption_result, items_state, index_state, *boxes], late.view_outputs,
            )

        review_preview = gr.Textbox(label="Caption file (preview)", interactive=False, lines=2, visible=False)

        with gr.Row(equal_height=True):
            # The buttons, or in their place the unsaved-changes bar.
            with gr.Column(scale=3) as review_buttons_col:
                with gr.Row(equal_height=True):
                    review_save_btn = gr.Button("Save", variant="primary", scale=1)
                    with gr.Column(scale=1) as review_recaption_col:
                        review_recaption_btn = gr.Button("Recaption")
                    # Separate component from Recaption on purpose - see ui.operation.
                    with gr.Column(scale=1, visible=False) as review_interrupt_col:
                        review_interrupt_btn = gr.Button("Interrupt", variant="stop")
            with gr.Column(scale=3, visible=False) as review_bar_col:
                with gr.Row(equal_height=True):
                    review_bar_text = gr.Markdown("Unsaved changes.")
                    review_bar_save_btn = gr.Button("Save", variant="primary", scale=0, min_width=90)
                    review_bar_cancel_btn = gr.Button("Cancel", scale=0, min_width=90)
                    review_bar_ignore_btn = gr.Button("Ignore", scale=0, min_width=90)
            review_save_on_move = gr.Checkbox(
                label="Save when moving to another image", value=state.current_cfg.review_save_on_move,
                scale=2,
            )
        pending_state = gr.State(None)
        recaption_result_state = gr.State(None)

        review_table = gr.Dataframe(
            headers=["File", "Status"], datatype=["str", "str"],
            interactive=False, row_count=(0, "dynamic"), buttons=[],
        )

        review_infotext = gr.Textbox(show_label=False, container=False, interactive=False)

        late.view_outputs = [
            review_infotext, items_state, index_state, review_image,
            loaded_state, shown_state, version_state, review_preview, review_table,
        ]
        late.act_outputs = [
            review_dir, *late.view_outputs, pending_state, review_bar_col, review_bar_text, review_buttons_col,
        ]
        late.preview = review_preview
        late.save_btn = review_save_btn
        late.bar_save_btn = review_bar_save_btn
        late.pending = pending_state
        late.save_on_move = review_save_on_move
        late.table = review_table
        run_controls = [
            review_recaption_btn, review_recaption_col, review_interrupt_col, review_interrupt_btn,
            review_prev_btn, review_next_btn, review_table,
            review_dir, review_browse_btn, review_scan_btn, review_clear_btn, review_save_btn,
        ]
        late.recaption_btn = review_recaption_btn
        late.recaption_outputs = [review_infotext, recaption_result_state, *run_controls]
        late.recaption_result = recaption_result_state

        review_bar_ignore_btn.click(_bar_ignore_ui, [pending_state, items_state], late.act_outputs)
        review_bar_cancel_btn.click(
            _bar_cancel_ui, [], [pending_state, review_bar_col, review_bar_text, review_buttons_col],
        )
        review_save_on_move.input(_save_on_move_ui, [review_save_on_move], [])
        # Components show their build-time value after a browser reload;
        # the render has to run once so its listeners exist before Scan.
        ctx.on_load(
            lambda: (state.current_cfg.review_save_on_move, next(_versions)),
            [], [review_save_on_move, version_state],
        )
        review_interrupt_btn.click(interrupt_review_ui, [], [review_interrupt_btn])

    return SimpleNamespace(
        tab=review_tab,
        run_controls=run_controls,
        dir=review_dir,
        scan_request=scan_request_state,
    )


# Nav controls (prev/next/table/dir/browse/scan/clear/Save), disabled while
# Review itself recaptions. The table's slot is always a no-op: it must
# stay interactive=False, or Gradio drops the highlight Styler - its
# select handler refuses instead.
_REVIEW_NAV_BUSY = (
    gr.update(interactive=False), gr.update(interactive=False), gr.update(),
    *(gr.update(interactive=False) for _ in range(5)),
)
_REVIEW_NAV_IDLE = (
    gr.update(interactive=True), gr.update(interactive=True), gr.update(),
    *(gr.update(interactive=True) for _ in range(5)),
)


def run_controls_update(op, ready: bool) -> tuple:
    """Updates for build()'s run_controls - the shared Recaption/Interrupt
    four (see operation.run_controls_update; Recaption needs a usable
    pipeline), plus the nav controls."""
    review_running = op is not None and op.kind == "review"
    review_nav = _REVIEW_NAV_BUSY if review_running else _REVIEW_NAV_IDLE
    return (*run_controls_update_for("review", op, ready), *review_nav)
