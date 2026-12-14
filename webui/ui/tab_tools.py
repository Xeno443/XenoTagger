"""The Tools tab: folder maintenance (core.tools) - one folder field, one
section per tool. Always open, like Review: no models, no pipeline needed.

Every Start button runs two steps:
  1. _plan_ui: a dry run (core.tools, apply=False) whose summary goes into
     the hidden pending box - "" when there's nothing to do (the infotext
     says why, no popup).
  2. _apply_ui, chained with .then(): its js= shows the summary in the
     browser's own confirm popup (works from another machine too, unlike
     the tkinter dialogs) and passes the box on - or CANCELLED. Only then
     does the real run happen.

A tool run is an operation (ui.operation, kind "tools") - quick file work,
no Interrupt - so Batch/Recaption can't start meanwhile and vice versa:
the Start buttons are disabled while any caption job runs (on_tick).
"""

from __future__ import annotations

import json
import logging
from typing import Callable

import gradio as gr

from backends import BACKENDS
from core import pipeline, tools
from core.tools import ToolResult
from ui import state
from ui.context import BuildContext
from ui.dialogs import browse_directory_ui
from ui.operation import current_operation, operation_blocked_by, operation_end, operation_lock, operation_start

log = logging.getLogger("app")  # fixed name, see app.py

CANCELLED = "\x00cancelled"
BACKUP_WARNING = "Make a backup first!"
LIST_LIMIT = 30  # entries per list in the infotext; the log has them all
REMOVE_OTHERS_LABEL = "Pieces the current pipeline doesn't make"


def _confirm_js(n_inputs: int) -> str:
    """The apply step's js=: it gets the step's input values (the pending
    summary first) and returns them for the Python handler."""
    return (
        f"(...args) => {{ const msg = args[0]; "
        f"const out = msg ? (confirm(msg) ? msg : {json.dumps(CANCELLED)}) : ''; "
        f"return [out, ...args.slice(1, {n_inputs})]; }}"
    )


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _bullets(items: list[str]) -> list[str]:
    lines = [f"- {item}" for item in items[:LIST_LIMIT]]
    if len(items) > LIST_LIMIT:
        lines.append(f"- ... and {len(items) - LIST_LIMIT} more (see the log)")
    return lines


# ------------------------------------------------------------------ tools

class _Tool:
    """One section's Start: how to run it and how to word its summary."""

    def __init__(self, title: str, verb: str, past: str, noun: str,
                 run: Callable[..., "ToolResult | str"], notes: Callable[..., list[str]] = lambda r, dry, *options: [],
                 option_names: tuple = ()):
        self.title, self.verb, self.past, self.noun = title, verb, past, noun
        self.run = run  # (folder, apply, *options) -> ToolResult, or a str saying why not
        self.notes = notes  # (result, dry, *options) -> extra summary lines
        self.option_names = option_names  # for the log, in the options' order

    def describe(self, options: tuple) -> str:
        """The options for the log: "first_is_trigger=True, overwrite=False"."""
        return ", ".join(f"{n}={v!r}" for n, v in zip(self.option_names, options)) or "no options"

    def summary(self, folder, result: ToolResult, dry: bool, options: tuple = ()) -> str:
        if dry and not result.changed:
            lines = [f"Nothing to {self.verb.lower()} in {folder}."]
        elif dry:
            lines = [f"{self.verb} {_count(result.changed, self.noun)} in {folder}?"]
        else:
            lines = [f"{self.past} {_count(result.changed, self.noun)}."]
        if result.changed:
            lines += self.notes(result, dry, *options)
        skipped = sum(result.skipped.values())
        if skipped:
            lines.append(f"Skipped {_count(skipped, 'image')}:")
            lines += [f"- {n} {reason}" for reason, n in result.skipped.items()]
        if result.failed:
            lines.append(f"Failed: {len(result.failed)}")
            lines += _bullets([f"{name}: {error}" for name, error in result.failed])
        return "\n".join(lines)


def _run_import(folder, apply, first_is_trigger, overwrite, delete_txt):
    return tools.import_captions(folder, state.current_cfg, BACKENDS, bool(first_is_trigger),
                                 bool(overwrite), bool(delete_txt), apply)


_IMPORT_KINDS = {"new": "new caption json", "added": "tag list added to a caption json",
                 "replaced": "tag list replaced in a caption json"}


def _import_notes(result: ToolResult, dry: bool, first_is_trigger, overwrite, delete_txt) -> list[str]:
    lines = [f"- {_count(result.notes[k], label)}" for k, label in _IMPORT_KINDS.items() if result.notes[k]]
    what = "deleted" if delete_txt else "rewritten as a clean tag list"
    return lines + [f"Their .txt files {'will be' if dry else 'were'} {what}."]


def _run_rerender(folder, apply, new_trigger):
    return tools.rerender(folder, state.current_cfg, BACKENDS, new_trigger or "", apply)


def _run_remove(folder, apply, which):
    if not which:
        return "Choose which pieces to remove."
    keep = pipeline.make_plan(state.current_cfg, BACKENDS).required_pieces
    if which == tools.EVERYTHING_ELSE and not keep:
        return "The current pipeline makes no pieces - set a backend to Run in Settings -> Pipeline first."
    return tools.remove_pieces(folder, state.current_cfg, BACKENDS, which, keep, apply)


def _remove_notes(result: ToolResult, dry: bool, *options) -> list[str]:
    pieces = ", ".join(f"{p} ({n})" for p, n in result.notes.items())
    return [f"{'Pieces to remove' if dry else 'Pieces removed'}: {pieces}",
            "A caption json left without pieces is deleted together with its .txt."]


def _handon_notes(result: ToolResult, dry: bool, *options) -> list[str]:
    n = result.notes.get("no .txt", 0)
    return [f"{_count(n, 'image')} of these have no .txt and end up without a caption."] if n else []


TOOLS = {
    "import": _Tool("Import captions", "Import", "Imported", "caption", _run_import, _import_notes,
                    ("first_is_trigger", "overwrite", "delete_txt")),
    "rerender": _Tool("Rewrite .txt files", "Rewrite", "Rewrote", ".txt file", _run_rerender,
                      option_names=("new_trigger",)),
    "remove": _Tool("Remove pieces", "Change", "Changed", "caption json", _run_remove, _remove_notes, ("which",)),
    "broken": _Tool("Delete unreadable jsons", "Delete", "Deleted", "unreadable caption json",
                    lambda folder, apply: tools.delete_broken(folder, apply)),
    "handon": _Tool("Hand on a dataset", "Delete", "Deleted", "caption json",
                    lambda folder, apply: tools.delete_jsons(folder, apply), _handon_notes),
}


# ------------------------------------------------------------------ handlers

def _plan_ui(key: str):
    tool = TOOLS[key]

    def plan(folder_text, *options):
        """-> (pending, infotext)."""
        why_not = operation_blocked_by()
        folder, error = tools.check_folder(folder_text)
        if why_not or error:
            return "", why_not or error
        result = tool.run(folder, False, *options)
        if isinstance(result, str):
            return "", result
        text = tool.summary(folder, result, dry=True, options=options)
        log.debug("Tools: %s dry run in %s (%s) - %s", tool.title, folder, tool.describe(options), text.replace("\n", " | "))
        if not result.changed:
            return "", text
        return f"{text}\n\n{BACKUP_WARNING}", "Waiting for confirmation..."
    return plan


def _apply_ui(key: str):
    tool = TOOLS[key]

    def apply(pending, folder_text, remove_choice, *options):
        """-> (infotext, remove dropdown)."""
        if not pending:
            return gr.update(), gr.update()
        if pending == CANCELLED:
            log.info("Tools: %s cancelled in the confirmation popup", tool.title)
            return "Cancelled - nothing changed.", gr.update()
        folder, error = tools.check_folder(folder_text)
        if error:
            return error, gr.update()
        with operation_lock:
            why_not = operation_blocked_by()
            if not why_not:
                operation_start("tools", f"Tools: {tool.title}")
        if why_not:
            return why_not, gr.update()
        try:
            result = tool.run(folder, True, *options)
        finally:
            operation_end()
        if isinstance(result, str):
            return result, gr.update()
        text = tool.summary(folder, result, dry=False, options=options)
        log.info("Tools: %s in %s (%s) - %s", tool.title, folder, tool.describe(options), text.replace("\n", " | "))
        return text, _remove_choices(folder_text, remove_choice)
    return apply


def _remove_choices(folder_text: str, current: str):
    folder, error = tools.check_folder(folder_text)
    found = tools.piece_ids_in(folder, state.current_cfg, BACKENDS) if not error else []
    choices = [(REMOVE_OTHERS_LABEL, tools.EVERYTHING_ELSE)] + [(p, p) for p in found]
    value = current if current in [v for _, v in choices] else tools.EVERYTHING_ELSE
    return gr.update(choices=choices, value=value)


def scan_ui(folder_text: str) -> str:
    folder, error = tools.check_folder(folder_text)
    if error:
        return error
    report = tools.scan(folder)
    lines = [f"Scanned {_count(report.images, 'image')} in {folder}."]
    if report.broken:
        lines.append(f"Unreadable caption jsons ({len(report.broken)}) - \"Delete unreadable jsons\" removes them:")
        lines += _bullets([f"{name}: {why}" for name, why in report.broken])
    if report.issues:
        lines.append(f"Last run had an issue ({len(report.issues)}) - Recaption them in Review or run Batch again:")
        lines += _bullets([f"{name}: {issue}" for name, issue in report.issues])
    if report.shared:
        lines.append(f"Sharing a name with another image ({len(report.shared)}) - rename one of each:")
        lines += _bullets(report.shared)
    if report.own:
        lines.append(f"Own captions ({report.own}) - \"Import captions\" turns them into caption jsons.")
    if len(lines) == 1:
        lines.append("No issues found.")
    log.info("Tools: scanned %s - %s", folder, " ".join(lines[1:]))
    return "\n".join(lines)


_TAGS_MODE_TEXT = {"own": "tags on their own line", "append": "tags appended to every caption",
                   "none": "no tags"}


def pipeline_summary() -> str:
    """The Pipeline panel: what the saved settings make - the ones the
    tools use (Remove pieces, Rewrite) - in a few short lines."""
    cfg = state.current_cfg
    plan = pipeline.make_plan(cfg, BACKENDS)
    if plan.tagger:
        tags = f"made by {plan.tagger.backend.label}"
    elif plan.tags_from_json:
        tags = f"read from the json ({plan.tag_backend.label} is off)"
    else:
        tags = "not made"
    captions = ", ".join(s.piece for s in plan.captioners) or "none"
    txt = [_TAGS_MODE_TEXT.get(cfg.pipeline_tags_mode, cfg.pipeline_tags_mode)]
    if cfg.pipeline_tags_mode != "none":
        txt.append(f"{cfg.pipeline_tag_style}, separator `{cfg.pipeline_tag_separator}`")
    txt.append("trigger word in front" if cfg.pipeline_trigger_on else "no trigger word")
    started = pipeline.status().state == "started"
    return (
        "### Pipeline\n"
        f"- Tags: {tags}.\n"
        f"- Captions: {captions}.\n"
        f"- .txt: {'; '.join(txt)}.\n"
        f"- {'Started' if started else 'Not started'}. Shows the saved settings."
    )


def start_buttons_update(n: int) -> Callable:
    """The tick/tab-select handler: Start buttons disabled while a caption
    job (not a tool run) is active."""
    def update():
        with operation_lock:
            op = current_operation()
            ok = op is None or op.kind == "tools"
        return tuple(gr.update(interactive=ok) for _ in range(n))
    return update


# ------------------------------------------------------------------ build

def build(ctx: BuildContext):
    with gr.Tab("Tools", id="tools") as tools_tab:
        with gr.Row():
            tools_dir = gr.Textbox(label="Directory of images", scale=4)
            browse_btn = gr.Button("Browse...", scale=1)

        # Sections as bordered panels (Column variant="panel", built in -
        # no CSS), three then two per row.
        with gr.Row(equal_height=True):
            with gr.Column(variant="panel"):
                gr.Markdown(
                    "### Import captions\n"
                    "Reads `.txt` tag lists into caption jsons, so their tags can be used and kept. "
                    "Images with tags in their json are skipped unless overwritten."
                )
                first_is_trigger = gr.Checkbox(label="First tag is the trigger word", value=False)
                overwrite = gr.Checkbox(label="Overwrite tags in json", value=False)
                delete_txt = gr.Checkbox(
                    label="Delete .txt after import", value=False,
                    info="Off: the .txt is rewritten as a clean tag list.",
                )
                import_btn = gr.Button("Import")
            with gr.Column(variant="panel"):
                gr.Markdown(
                    "### Rewrite .txt files\n"
                    "Writes every `.txt` again from its caption json with the Output settings - "
                    "a json with only tags as a clean tag list. Images whose last run had an issue are skipped."
                )
                new_trigger = gr.Textbox(
                    label="New trigger word", placeholder="Leave empty to keep each image's trigger word",
                )
                rerender_btn = gr.Button("Rewrite")
            with gr.Column(variant="panel"):
                gr.Markdown(
                    "### Remove pieces\n"
                    "Removes pieces from the caption jsons and rewrites each `.txt`. "
                    "A json left without pieces is deleted with its `.txt`."
                )
                remove_choice = gr.Dropdown(
                    label="Remove", choices=[(REMOVE_OTHERS_LABEL, tools.EVERYTHING_ELSE)],
                    value=tools.EVERYTHING_ELSE, interactive=True,
                )
                remove_btn = gr.Button("Remove")

        with gr.Row(equal_height=True):
            with gr.Column(variant="panel"):
                gr.Markdown(
                    "### Scan and fix issues\n"
                    "Lists unreadable caption jsons, images whose last run had an issue, and images sharing a "
                    "name. Deleting an unreadable json keeps the image's `.txt`."
                )
                with gr.Row():
                    scan_btn = gr.Button("Scan")
                    broken_btn = gr.Button("Delete unreadable jsons")
            with gr.Column(variant="panel"):
                gr.Markdown(
                    "### Hand on a dataset\n"
                    "Deletes every caption json and keeps the images and `.txt` files."
                )
                handon_btn = gr.Button("Delete caption jsons")
            with gr.Column(variant="panel"):
                pipeline_md = gr.Markdown(pipeline_summary())

        tools_infotext = gr.Textbox(show_label=False, container=False, interactive=False, max_lines=40)
        pending = gr.Textbox(visible=False)

        browse_btn.click(browse_directory_ui, [tools_dir], [tools_dir])
        tools_dir.change(_remove_choices, [tools_dir, remove_choice], [remove_choice], trigger_mode="always_last")
        tools_tab.select(_remove_choices, [tools_dir, remove_choice], [remove_choice])
        tools_tab.select(pipeline_summary, [], [pipeline_md])
        ctx.on_load(pipeline_summary, [], [pipeline_md])
        scan_btn.click(scan_ui, [tools_dir], [tools_infotext])

        starts = {
            "import": (import_btn, [first_is_trigger, overwrite, delete_txt]),
            "rerender": (rerender_btn, [new_trigger]),
            "remove": (remove_btn, [remove_choice]),
            "broken": (broken_btn, []),
            "handon": (handon_btn, []),
        }
        for key, (btn, options) in starts.items():
            inputs = [pending, tools_dir, remove_choice, *options]
            btn.click(_plan_ui(key), [tools_dir, *options], [pending, tools_infotext]).then(
                _apply_ui(key), inputs, [tools_infotext, remove_choice], js=_confirm_js(len(inputs)),
            )

        buttons = [btn for btn, _ in starts.values()]
        gate = start_buttons_update(len(buttons))
        ctx.on_tick(gate, [], buttons)
        ctx.on_load(gate, [], buttons)
        tools_tab.select(gate, [], buttons)

    return tools_tab
