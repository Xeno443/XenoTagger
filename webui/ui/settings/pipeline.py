"""Settings -> Pipeline: what runs (one box per backend - a traffic light,
Run, and for llama its variants), the Output settings, and Start/Stop/
Restart. The first Settings sub-tab. core.pipeline does the work; this is
only its page.

Start and Restart save pending Settings changes first (wired in
ui.tab_settings, which owns Save) so the pipeline never runs stale
settings by surprise. A started pipeline keeps the settings it started
with; a Save while it runs only says "restart to apply" (toast + status
bar).

Start/Stop/Restart (and "Start pipeline at launch") run in a thread of
their own (_progress_ui): a page reload or a closed tab mid-start no
longer aborts the start.

Lights come from ui.pipeline_status' snapshot (refreshed on the frame's
8s timer and after Start/Stop): 🟢 ready, 🟡 set up but not running, 🔴
something missing (Run disabled) or stopped unexpectedly.
"""

from __future__ import annotations

import itertools
import logging
import queue
import threading
from dataclasses import replace
from types import SimpleNamespace

import gradio as gr

from backends import BACKENDS
from core import pipeline
from core.backend import Backend
from core.config import AppConfig
from ui import pipeline_status, state
from ui.context import BuildContext
from ui.notify import notify
from ui.operation import operation_blocked_by

log = logging.getLogger("app")  # fixed name, see app.py

# Backends whose box has a variant list, in registry order.
_VARIANT_BACKENDS = [b for b in BACKENDS if b.role == "captioner" and b.variant_label]
_versions = itertools.count(1)  # fresh values for the variant lists' re-render triggers

_SAMPLE_TAGS = ["anthro", "wolf", "solo", "standing", "forest", "smiling", "looking_at_viewer", "grey_fur"]
_SAMPLE_CAPTIONS = [
    "A grey wolf stands in a forest, smiling.",
    "A grey anthropomorphic wolf with a bushy tail stands upright in a sunlit forest clearing.",
    "An anthro wolf with grey fur standing among trees, smiling at the viewer.",
]


# What "Use tags" puts in front of a prompt without {tags} - the wording
# readme/tab-settings-pipeline.md's examples found to work (tags first).
_TAGS_SENTENCE = "Reference tags for this image, predicted automatically and possibly wrong: {tags}."


def _toggle_tags(checked: bool, prompt: str) -> tuple[str, bool]:
    """(prompt, box value) after a click on "Use tags". The box only
    mirrors whether the prompt has {tags}: checking puts _TAGS_SENTENCE in
    front, unchecking removes it again - but {tags} in the user's own
    wording is left alone (cutting it out would break their sentence)."""
    prompt = prompt or ""
    if checked:
        if "{tags}" not in prompt:
            prompt = f"{_TAGS_SENTENCE} {prompt}".strip()
        return prompt, True
    if _TAGS_SENTENCE in prompt:
        prompt = prompt.replace(_TAGS_SENTENCE, "", 1).strip()
    elif "{tags}" in prompt:
        notify("This prompt uses {tags} in its own wording. Edit the prompt to remove it.", level="warning")
    return prompt, "{tags}" in prompt


def _what_it_does(b: Backend) -> str:
    if b.role == "tagger":
        return ("Produces tags. Not set to Run: the captioners use the tags already in each "
                "image's caption file instead.")
    if b.variant_label:
        text = "Writes one caption per enabled variant."
        if b.takes_tags == "optional":
            text += " Use tags adds the image's tags to the prompt ({tags} marks the spot)."
        return text
    return "Writes one caption." + (" Needs the image's tags." if b.takes_tags == "required" else "")


def _header(b: Backend, snap: pipeline_status.Snapshot) -> str:
    lines = [f"### {snap.lights.get(b.id, '')} {b.label}", _what_it_does(b)]
    if b.has_models:
        lines.append(b.model_status(state.current_cfg))
    return "  \n".join(lines)


def _status_text() -> str:
    st = pipeline.status()
    snap = pipeline_status.snapshot()
    text = f"**Pipeline: {pipeline_status.status_text(snap) if st.state == snap.state else st.state}**"
    if st.message:
        text += f"  \n{st.message}"
    if snap.restart_needed:
        text += "  \nSettings were saved since it started - Restart to apply them."
    return text


def _button_updates():
    """(Start, Stop, Restart) interactive, by pipeline state."""
    s = pipeline.status().state
    return (
        gr.update(interactive=s == "stopped"),
        gr.update(interactive=s == "started"),
        gr.update(interactive=s == "started"),
    )


# The radios' labels; the values come from core.config.LIMITS (via pipeline).
_TAGS_MODE_LABELS = {"own": "On their own line", "append": "Appended to every caption",
                     "none": "Not written (only fed to captioners)"}
_TAG_STYLE_LABELS = {"spaces": "Spaces (grey fur)", "underscores": "Underscores (grey_fur)"}


def _updates_from_ui(start_at_launch, *values) -> dict:
    """AppConfig updates from the page's inputs (see save_inputs' order)."""
    n_run, n_var = len(BACKENDS), len(_VARIANT_BACKENDS)
    runs, variants = values[:n_run], values[n_run:n_run + n_var]
    trigger_on, trigger_word, tags_mode, separator, style = values[n_run + n_var:]
    return dict(
        pipeline_start_at_launch=bool(start_at_launch),
        pipeline_run=[b.id for b, on in zip(BACKENDS, runs) if on],
        pipeline_variants={b.id: [dict(v) for v in vs] for b, vs in zip(_VARIANT_BACKENDS, variants)},
        pipeline_trigger_on=bool(trigger_on),
        trigger_word=trigger_word or "",
        pipeline_tags_mode=tags_mode,
        pipeline_tag_separator=separator,
        pipeline_tag_style=style,
    )


def collect_settings(*values) -> dict:
    return _updates_from_ui(*values)


def load_values(cfg: AppConfig) -> tuple:
    """save_inputs' values from cfg (page load - see ui.tab_settings),
    plus fresh values for the variant lists' re-render triggers."""
    return (
        cfg.pipeline_start_at_launch,
        *(b.id in cfg.pipeline_run for b in BACKENDS),
        *(pipeline.variants_for(cfg, b) for b in _VARIANT_BACKENDS),
        cfg.pipeline_trigger_on, cfg.trigger_word, cfg.pipeline_tags_mode,
        cfg.pipeline_tag_separator, cfg.pipeline_tag_style,
        *(next(_versions) for _ in _VARIANT_BACKENDS),
    )


def _preview_ui(*values):
    """(problems, preview) for the page's current, unsaved values."""
    cfg = replace(state.current_cfg, **_updates_from_ui(*values))
    plan = pipeline.make_plan(cfg, BACKENDS)
    notes = [f"⚠ {p}" for p in plan.problems]
    if plan.tags_from_json:
        notes.append(
            f"ℹ {plan.tag_backend.label} isn't set to Run: tags come from each image's caption file. "
            f"Images without tags fail the steps that need them; Single needs tags typed in."
        )
    captions = [_SAMPLE_CAPTIONS[i % len(_SAMPLE_CAPTIONS)] for i, _ in enumerate(plan.captioners)]
    tags = _SAMPLE_TAGS if plan.tag_backend is not None else None
    preview = pipeline.render(cfg, captions, tags, cfg.trigger_word)
    return "  \n".join(notes), preview


def _progress_ui(*steps):
    """Runs start/stop generators one after another in a thread of their
    own and streams their progress into (status line, buttons), with a
    toast on each outcome. steps: (make_generator, toast) pairs - made
    when their turn comes, so a restart's start reads the settings after
    its stop.

    Not iterated here directly: Gradio closes this generator when the page
    reloads or closes, and a start closed mid-load aborts and unloads
    everything. The thread finishes the job either way; every page sees
    the result in the status line and lights (core.pipeline.status())."""
    q: "queue.Queue" = queue.Queue()

    def worker():
        try:
            for make, toast in steps:
                for p in make():
                    q.put((p, toast))
        except Exception as exc:  # noqa: BLE001 - report it, don't kill the thread silently
            log.exception("Pipeline start/stop failed")
            q.put((pipeline.Progress(f"Pipeline start/stop failed: {exc}", done=True, ok=False), True))
        finally:
            q.put(None)

    threading.Thread(target=worker, daemon=True, name="pipeline-start-stop").start()
    while (item := q.get()) is not None:
        p, toast = item
        yield (_status_text(), *_button_updates())
        if p.done and toast:
            notify(p.message, level="info" if p.ok else "warning")
    yield (_status_text(), *_button_updates())


def _start():
    return pipeline.start_pipeline(state.current_cfg, BACKENDS)


def start_ui():
    if blocked := operation_blocked_by():
        yield (blocked, *_button_updates())
        return
    yield from _progress_ui((_start, True))


def stop_ui():
    if blocked := operation_blocked_by():
        yield (blocked, *_button_updates())
        return
    yield from _progress_ui((pipeline.stop_pipeline, True))


def restart_ui():
    if blocked := operation_blocked_by():
        yield (blocked, *_button_updates())
        return
    yield from _progress_ui((pipeline.stop_pipeline, False), (_start, True))


_autostart_done = False


def autostart_ui():
    """"Start pipeline at launch" - chained after the frame's startup check
    on page load, so only the first page load after app start acts."""
    global _autostart_done
    cfg = state.current_cfg
    if _autostart_done or not cfg.pipeline_start_at_launch or pipeline.status().state != "stopped":
        _autostart_done = True
        yield (_status_text(), *_button_updates())
        return
    _autostart_done = True
    notify("Starting the pipeline (Start pipeline at launch is on)...")
    yield from _progress_ui((lambda: pipeline.start_pipeline(cfg, BACKENDS), True))


def _tick_ui():
    snap = pipeline_status.snapshot()
    return (
        _status_text(), *_button_updates(),
        *(gr.update(value=_header(b, snap)) for b in BACKENDS),
        *(gr.update(interactive=b.id not in snap.unavailable) for b in BACKENDS),
    )


def _variant_list(backend: Backend, cfg: AppConfig) -> tuple[gr.State, gr.State]:
    """A backend's editable variant rows. gr.render re-runs only when
    `version` changes (add/remove/page load), not on every edit - edits
    write straight into the variants state, so typing never re-renders
    (which would drop focus).

    For a backend with optional tags, each row also has "Use tags" (see
    _toggle_tags): no setting of its own, it mirrors {tags} in the prompt.
    Always usable - with no tagger set to Run, the tags come from each
    image's caption file."""
    variants = gr.State(pipeline.variants_for(cfg, backend))
    version = gr.State(0)
    with_tags = backend.takes_tags == "optional"

    def _setter(i, key):
        def set_field(value, current):
            current[i][key] = value
            return current
        return set_field

    def _remover(i):
        def remove(current):
            return current[:i] + current[i + 1:], next(_versions)
        return remove

    # concurrency_limit=1: page load triggers this twice at once, and two
    # parallel renders both keep their listeners (Gradio's cleanup of the
    # previous render's listeners assumes renders run one at a time) -
    # every field then had two, mismatched with the browser's fields:
    # edits never reached `variants` and one Remove removed two rows.
    @gr.render(inputs=[variants], triggers=[version.change], concurrency_limit=1)
    def _rows(current):
        for i, v in enumerate(current):
            # Not equal_height: the field grows with its text, the rest
            # of the row stays one line high. interactive=True explicitly:
            # rendered components don't get Gradio's "is an event input"
            # default, so any with a value came out read-only.
            with gr.Row():
                with gr.Column(scale=0, min_width=110):
                    on = gr.Checkbox(value=v["on"], label="Enable", container=False, interactive=True)
                    if with_tags:
                        tags = gr.Checkbox(
                            value="{tags}" in v["value"], label="Use tags", container=False,
                            interactive=True,
                        )
                name = gr.Textbox(
                    value=v["name"], placeholder="Name", show_label=False, container=False,
                    scale=1, min_width=120, interactive=True,
                )
                value = gr.Textbox(
                    value=v["value"], placeholder=backend.variant_label, show_label=False,
                    container=False, scale=4, lines=1, max_lines=8, interactive=True,
                )
                remove = gr.Button("Remove", scale=0, min_width=80)
            # .change, not .input: a Textbox's input fires only on key
            # presses (a mouse paste never sent it), and .input's default
            # trigger mode dropped keystrokes typed while one was in flight -
            # .change defaults to always sending the latest value.
            on.change(_setter(i, "on"), [on, variants], [variants])
            name.change(_setter(i, "name"), [name, variants], [variants])
            value.change(_setter(i, "value"), [value, variants], [variants])
            remove.click(_remover(i), [variants], [variants, version])
            if with_tags:
                # .input on the box: a user click only, so the value set
                # below (prompt edited -> box follows) never loops back.
                tags.input(_toggle_tags, [tags, value], [value, tags])
                value.change(lambda text: "{tags}" in (text or ""), [value], [tags])

    add = gr.Button("Add variant", size="sm")
    add.click(
        lambda current: (current + [dict(on=True, name=f"variant{len(current) + 1}", value="")], next(_versions)),
        [variants], [variants, version],
    )
    return variants, version


def build(ctx: BuildContext):
    cfg = state.current_cfg
    snap = pipeline_status.snapshot()
    with gr.Tab("Pipeline", id="pipeline-settings") as pipeline_settings_tab:
        gr.Markdown(
            "What runs when you caption, and how its output is put together into "
            "the .txt. The tagger runs first, so captioners can use its tags. "
            "Start loads everything that's set to Run (and saves pending changes "
            "first); Single and Batch work while the pipeline is started."
        )
        status_md = gr.Markdown(_status_text())
        with gr.Row():
            start_btn = gr.Button("Start pipeline", variant="primary")
            stop_btn = gr.Button("Stop pipeline")
            restart_btn = gr.Button("Restart pipeline")
        start_at_launch = gr.Checkbox(label="Start pipeline at launch", value=cfg.pipeline_start_at_launch)
        problems_md = gr.Markdown()

        headers, runs, variant_states, versions = [], [], [], []
        for b in BACKENDS:
            with gr.Column(variant="panel"):
                headers.append(gr.Markdown(_header(b, snap)))
                runs.append(gr.Checkbox(
                    label="Run", value=b.id in cfg.pipeline_run, interactive=b.id not in snap.unavailable,
                ))
                if b in _VARIANT_BACKENDS:
                    variants, version = _variant_list(b, cfg)
                    variant_states.append(variants)
                    versions.append(version)

        gr.Markdown("### Output")
        with gr.Column(variant="panel"):
            with gr.Row(equal_height=True):
                trigger_on = gr.Checkbox(label="Trigger word at the start of every line", value=cfg.pipeline_trigger_on)
                trigger_word = gr.Textbox(
                    label="Trigger word", value=cfg.trigger_word,
                    info="Prefills the trigger field on Single and Batch.",
                )
        with gr.Column(variant="panel"):
            with gr.Row(equal_height=True):
                tags_mode = gr.Radio(
                    choices=[(_TAGS_MODE_LABELS[v], v) for v in pipeline.TAGS_MODES],
                    value=cfg.pipeline_tags_mode, label="Tag handling", scale=3,
                )
                separator = gr.Textbox(label="Tag separator", value=cfg.pipeline_tag_separator, scale=1, min_width=100)
                style = gr.Radio(
                    choices=[(_TAG_STYLE_LABELS[v], v) for v in pipeline.TAG_STYLES],
                    value=cfg.pipeline_tag_style, label="Tag style", scale=2,
                )
        preview = gr.Textbox(label="Preview (made-up captions and tags)", lines=4, interactive=False)

        save_inputs = [start_at_launch, *runs, *variant_states, trigger_on, trigger_word, tags_mode, separator, style]
        for component in save_inputs:
            component.change(_preview_ui, save_inputs, [problems_md, preview])

        status_outputs = [status_md, start_btn, stop_btn, restart_btn]
        ctx.after_pipeline_change(stop_btn.click(stop_ui, [], status_outputs))

    ctx.on_tick(_tick_ui, [], [*status_outputs, *headers, *runs])
    ctx.on_load(_tick_ui, [], [*status_outputs, *headers, *runs])
    ctx.on_load(_preview_ui, save_inputs, [problems_md, preview])

    return SimpleNamespace(
        tab=pipeline_settings_tab,
        tab_label="Pipeline",
        tab_id="pipeline-settings",
        gated=True,
        save_inputs=save_inputs,
        # load_values() also bumps the variant lists' re-render triggers.
        load_outputs=[*save_inputs, *versions],
        # ui.tab_settings wires these two after Save (see the docstring).
        start_btn=start_btn,
        restart_btn=restart_btn,
        status_outputs=status_outputs,
        # app.py chains this after its startup check (see autostart_ui).
        autostart=autostart_ui,
    )
