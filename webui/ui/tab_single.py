"""Single image tab - one uploaded image through the started pipeline
(core.pipeline.caption_pieces): a trigger box, a tags box, one box per
caption made and a read-only wolf.txt preview - Review's per-piece boxes
for an image that isn't on disk.

The tags box is fixed (built once, never hidden, outside the render) and
is both input and output: filled before Caption, its tags are used and
the tagger doesn't run on the image; empty, the tagger makes them and they
appear in it - or, with no tagger set to Run, Caption asks for tags first
(when a step needs them). Edited after a run, the next Caption remakes the
captions from the edited tags. A new image empties it.

The result (made_state) is {"cfg", "loaded"}: the config the pipeline
started with (the preview and Save render with it, like a Batch run) and
a core.review.Loaded of kind "json" holding the pieces with their
metadata (pipeline.piece_data). Edits work like Review's: a hand edit
keeps the piece's metadata and adds "edited"; an empty box leaves the
piece out (no Delete/Restore - nothing is on disk yet).

Save asks where to write wolf.txt (an upload is always a temp copy -
browsers never tell the page a file's real path) and writes wolf.xtag.json
next to it, replacing one that's there (core.review.save_new). A new image
(upload, drop, clear) or another Caption drops the result without asking.

Render pattern from Review (see its module docstring for why): the boxes
are a gr.render triggered only by version_state; their values never go
into a State. Save and the preview are wired inside the render with the
boxes as inputs (the fixed trigger box too); the preview listens to
.input/.blur, which a re-render doesn't fire. interactive=True explicitly,
concurrency_limit=1. The tags box has elem_id "single_tags_box" for
static/tag_autocomplete.js.
"""

from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import gradio as gr

from backends import BACKENDS
from core import pipeline, review, xtag
from core.review import Loaded
from ui import pipeline_status, state
from ui.context import BuildContext
from ui.dialogs import ask_caption_path
from ui.operation import (
    COL_HIDDEN, COL_SHOWN, INTERRUPT_RESET, RUN_BUSY, RUN_IDLE, interrupt_button_ui, operation_blocked_by,
    operation_end, operation_should_stop, operation_start,
)
from ui.operation import run_controls_update as run_controls_update_for

log = logging.getLogger("app")  # fixed name, see app.py

_versions = itertools.count(1)  # fresh values for version_state
# The tag piece shown in the fixed tags box (the registry's tagger - also
# where tags typed in go when no tagger runs, see Plan.tag_backend).
_TAG_PIECE = next((b.id for b in BACKENDS if b.role == "tagger"), None)
_TYPED_MODEL = "typed in"  # "model" of a tag piece that came from the tags box
_SAVE_ON = gr.update(interactive=True)
_SAVE_OFF = gr.update(interactive=False)
_RESULT_NOOP = (gr.update(), gr.update(), gr.update(), gr.update())  # made, version, preview, Save


def _preview(made: Optional[dict], trigger: str, texts: dict[str, Optional[str]]) -> str:
    if made is None:
        return ""
    return review.preview(made["cfg"], BACKENDS, made["loaded"], trigger or "", texts)


def _result_view(made: Optional[dict], trigger: str) -> tuple:
    """(made_state, version_state, preview, Save button) for showing a
    result fresh - or nothing, for None."""
    if made is None:
        return None, next(_versions), "", _SAVE_OFF
    texts = {p: d["text"] for p, d in made["loaded"].pieces.items()}
    return made, next(_versions), _preview(made, trigger, texts), _SAVE_ON


def _typed_tag_piece(plan, tags_text: str, made: Optional[dict]) -> Optional[dict]:
    """The tag piece's json entry for tags from the tags box (None: box
    empty or nothing uses tags). Unchanged since the last result: that
    piece as it was (Hydra's stays Hydra's); otherwise typed in now."""
    names = pipeline.text_to_tags(tags_text or "")
    if not names or plan.tag_backend is None:
        return None
    text = pipeline.tags_to_text(names)
    previous = made["loaded"].pieces.get(plan.tag_backend.id) if made else None
    if previous is not None and previous["text"] == text:
        return dict(previous)
    return {"text": text, "made": xtag.made_stamp(), "model": _TYPED_MODEL}


def run_single_ui(image_path, trigger_word: str, tags_text: str, made_before: Optional[dict]):
    """Caption's click. Outputs: infotext, made_state, version_state,
    preview, Save, tags box, then Caption/Interrupt's four run controls."""
    no_controls = (gr.update(), gr.update(), gr.update(), gr.update())
    keep_tags = gr.update()
    blocked = operation_blocked_by()
    if blocked:
        yield blocked, *_RESULT_NOOP, keep_tags, RUN_BUSY, gr.update(), gr.update(), gr.update()
        return
    if not image_path:
        yield "Please choose an image first.", *_RESULT_NOOP, keep_tags, *no_controls
        return
    plan = pipeline.running_plan()
    if plan is None:
        yield "Start the pipeline first (Settings -> Pipeline).", *_RESULT_NOOP, keep_tags, *no_controls
        return
    typed = _typed_tag_piece(plan, tags_text, made_before)
    if plan.tags_from_json and typed is None:
        log.info("Single: caption refused - no tags typed in and %s isn't set to Run", plan.tag_backend.label)
        yield (f"Type or paste the tags first - {plan.tag_backend.label} isn't set to Run, "
               f"so it doesn't make them."), *_RESULT_NOOP, keep_tags, *no_controls
        return

    operation_start("single", "Single-image captioning")
    worker_started = False
    try:
        log.info("Single-image caption requested: %s%s", image_path, " (tags typed in)" if typed else "")
        if typed:
            log.debug("Single: typed-in tags: %s", typed["text"])
        running_state = (RUN_IDLE, COL_HIDDEN, COL_SHOWN, INTERRUPT_RESET)
        idle_state = (RUN_IDLE, COL_SHOWN, COL_HIDDEN, INTERRUPT_RESET)
        yield "Processing...", *_result_view(None, trigger_word), keep_tags, *running_state

        # caption_pieces blocks, so it runs in a worker thread; on_stage
        # reaches this generator through the queue, so the infotext can
        # show which step is running.
        q: "queue.Queue" = queue.Queue()
        result_holder = {}
        existing = {plan.tag_backend.id: typed["text"]} if typed else {}

        def worker():
            try:
                result_holder["result"] = pipeline.caption_pieces(
                    plan, image_path, existing,
                    should_stop=lambda: operation_should_stop("single") or bool(pipeline_status.snapshot().not_ready),
                    on_stage=q.put,
                )
            except Exception as exc:  # noqa: BLE001 - surface to UI, don't crash app
                log.exception("Single-image caption failed")
                result_holder["error"] = str(exc)
            finally:
                operation_end()  # the worker's job, not the generator's - see tab_batch.run_batch_ui
            q.put(None)

        start = time.monotonic()
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        worker_started = True
        while (stage := q.get()) is not None:
            yield f"{stage}...", *_RESULT_NOOP, keep_tags, *no_controls
        thread.join()

        if "error" in result_holder:
            yield f"Captioning failed: {result_holder['error']}", *_RESULT_NOOP, keep_tags, *idle_state
            return
        result = result_holder["result"]
        elapsed = f"{time.monotonic() - start:.1f}s"
        # Interrupt clicked: a second click stops the pipeline, which shows
        # up as a broken connection - still just "interrupted" to the user.
        if result.interrupted or operation_should_stop("single"):
            status = f"Interrupted after {elapsed}."
        elif result.errors:
            status = f"Finished in {elapsed} with problems: " + " ".join(result.errors)
        else:
            notes = "; ".join(f"{piece}: {out.note}" for piece, out in result.outputs.items() if out.note)
            status = f"Finished in {elapsed}" + (f" ({notes})" if notes else "") + "."
        outcome = "interrupted" if status.startswith("Interrupted") else (
            "finished with problems" if result.errors else "finished")
        summary = pipeline.timing_summary(result)
        log.info("Single: %s after %s%s", outcome, elapsed, f" - {summary}" if summary else "")
        # Whatever was made is shown (and can be saved), even after an
        # interrupt or a failed step. Typed-in tags are part of the result.
        made = None
        if result.new:
            made_ids = result.new + ([plan.tag_backend.id] if typed else [])
            order = pipeline.piece_order(plan.cfg, plan.registry, made_ids)
            pieces = {p: (typed if typed and p == plan.tag_backend.id else pipeline.piece_data(plan, result, p))
                      for p in order}
            made = {"cfg": plan.cfg, "loaded": Loaded("json", (trigger_word or "").strip(), pieces)}
        tag_piece = plan.tag_backend.id if plan.tag_backend else None
        tags_out = result.pieces.get(tag_piece, "") if tag_piece else keep_tags
        yield status, *_result_view(made, trigger_word), tags_out, *idle_state
    finally:
        if not worker_started:
            operation_end()


def interrupt_single_ui():
    return interrupt_button_ui("single")


def clear_single_result_ui(trigger_word: str) -> tuple:
    """Wired to the image box's .upload() and .clear() - a new image or an
    emptied slot, so a stale result never lingers next to it, and the tags
    box empties (the last image's tags must not be reused for this one).
    Not .change(): that also fired when switching back to the tab, wiping
    the result of the still-loaded image. (A drop onto a loaded image is a
    clear + upload - see static/image_drag_replace.js.) Outputs:
    result_outputs, then the tags box."""
    return "", *_result_view(None, trigger_word), ""


def _handlers(made: Optional[dict], keys: list[str]):
    """Made per render: they close over the shown result and the rendered
    box keys, and take the tags box's value, then the boxes' values, as
    their last arguments. The tags box counts for the result's tag piece
    (a result without one has nothing to edit there)."""

    def texts_of(tags, values) -> dict[str, Optional[str]]:
        texts = dict(zip(keys, values))
        if _TAG_PIECE is not None:
            texts[_TAG_PIECE] = tags
        return texts

    def preview(trigger, tags, *values):
        return _preview(made, trigger, texts_of(tags, values))

    def save(image_path, trigger, tags, *values):
        """Outputs: infotext, made_state, version_state, preview, Save."""
        if made is None or not image_path:
            return "Nothing to save.", *_RESULT_NOOP
        txt_path = ask_caption_path(Path(image_path).name)
        if txt_path is None:
            log.info("Single: save cancelled")
            return "Save cancelled.", *_RESULT_NOOP
        try:
            result = review.save_new(txt_path, made["cfg"], BACKENDS, made["loaded"], trigger or "",
                                     texts_of(tags, values))
        except OSError as exc:
            log.warning("Single: could not save %s: %s", txt_path, exc)
            return f"Not saved: {exc}", *_RESULT_NOOP
        if not result.ok:
            return result.message, *_RESULT_NOOP
        # The saved pieces become the new baseline: tags in their stored
        # form, "(edited ...)" in the labels of hand-edited ones.
        saved = {"cfg": made["cfg"], "loaded": Loaded("json", result.doc.trigger, result.doc.pieces)}
        return result.message, *_result_view(saved, trigger)

    return SimpleNamespace(preview=preview, save=save)


def build(ctx: BuildContext):
    cfg = state.current_cfg
    # interactive=False at construction: the very first paint, before
    # demo.load's chain has run even once, would otherwise show the tab
    # clickable regardless of whether the pipeline is started. Corrected
    # by the frame's startup check (app.py's _startup_ui); Batch does the
    # same.
    with gr.Tab("Single image", id="single", interactive=False) as single_tab:
        made_state = gr.State(None)
        version_state = gr.State(0)
        late = SimpleNamespace()  # built below the render, used only when it runs

        with gr.Row():
            with gr.Column():
                # elem_id: static/image_drag_replace.js lets a new image
                # be dropped onto an already loaded one.
                single_image = gr.Image(
                    type="filepath", label="Image", sources=["upload"],
                    elem_id="single_image",
                )
            with gr.Column():
                single_trigger = gr.Textbox(label="Trigger word", value=cfg.trigger_word)
                single_tags = gr.Textbox(
                    label="Tags", lines=2, max_lines=20, elem_id="single_tags_box",
                    placeholder="Type or paste tags, comma-separated - or leave empty and Hydra "
                                "makes them (when it's set to Run).",
                )

                # concurrency_limit=1: two renders at once leave both
                # renders' listeners alive - doubled events.
                @gr.render(inputs=[made_state], triggers=[version_state.change], concurrency_limit=1)
                def _boxes(made: Optional[dict]):
                    keys: list[str] = []
                    boxes: list[gr.Textbox] = []
                    if made is not None:
                        for piece, data in made["loaded"].pieces.items():
                            if piece == _TAG_PIECE:
                                continue  # shown in the fixed tags box
                            boxes.append(gr.Textbox(
                                value=data["text"], label=review.piece_label(piece, data),
                                lines=2, max_lines=20, interactive=True,
                            ))
                            keys.append(piece)
                    h = _handlers(made, keys)
                    inputs = [single_trigger, single_tags, *boxes]
                    for box in inputs:
                        # Not .change - a re-render fires that too (see tab_review).
                        box.input(h.preview, inputs, [late.preview], trigger_mode="always_last")
                        box.blur(h.preview, inputs, [late.preview])
                    late.save_btn.click(h.save, [single_image, *inputs], late.result_outputs)

                single_preview = gr.Textbox(label="Caption file (preview)", interactive=False, lines=2)
        # Confirmed live: a Row of exactly two plain gr.Column()s (no
        # CSS at all) aligns correctly with Row A above. So instead of
        # stacking Caption/Interrupt inside one shared Column (which
        # needed CSS overrides that threw alignment off), each gets
        # its OWN Column, and it's the whole COLUMN's visibility that
        # toggles - not just the button inside it. At any moment
        # exactly two of these three Columns are visible (Caption+Save
        # idle, Interrupt+Save running) - always that same proven
        # "Row of two plain Columns" shape, whichever two they are.
        with gr.Row():
            with gr.Column() as single_run_col:
                single_run_btn = gr.Button("Caption", variant="primary")
            # Separate component from single_run_btn on purpose - see
            # the Operation tracking section: an Interrupt that shares
            # the same button/event as the long-running call would sit
            # queued behind it and never actually reach the server
            # while captioning is in flight.
            with gr.Column(visible=False) as single_interrupt_col:
                single_interrupt_btn = gr.Button("Interrupt", variant="stop")
            with gr.Column():
                single_save_btn = gr.Button("Save", interactive=False)
        single_infotext = gr.Textbox(show_label=False, container=False, interactive=False)

        result_outputs = [single_infotext, made_state, version_state, single_preview, single_save_btn]
        late.preview = single_preview
        late.save_btn = single_save_btn
        late.result_outputs = result_outputs
        run_controls = [single_run_btn, single_run_col, single_interrupt_col, single_interrupt_btn]

        single_run_btn.click(
            run_single_ui, [single_image, single_trigger, single_tags, made_state],
            [*result_outputs, single_tags, *run_controls],
        )
        single_interrupt_btn.click(interrupt_single_ui, [], [single_interrupt_btn])
        single_image.upload(clear_single_result_ui, [single_trigger], [*result_outputs, single_tags])
        single_image.clear(clear_single_result_ui, [single_trigger], [*result_outputs, single_tags])

    return SimpleNamespace(tab=single_tab, run_controls=run_controls)


def run_controls_update(op, ready: bool) -> tuple:
    """Updates for build()'s run_controls - see operation.run_controls_update."""
    return run_controls_update_for("single", op, ready)
