"""Settings -> API: the remote-control API's switch (read at app launch -
Restart app applies it), the optional key and the two safety switches
"Allow changing settings" and "Allow model downloads" (all three apply on
Save). Never gated: nothing here touches a running job.

The key is stored only as a hash (core.apikey, cfg.api_key_hash), so it
can't be shown again: the page says whether one is set, and the "New API
key" box takes a typed or generated one, saved on Save. Typing the current
key again changes nothing. "Remove the key" clears it on Save, whatever
the box holds. After every Save (after_save) the box is emptied and
"Remove" unticked - also on page load (load_values).
"""

from __future__ import annotations

from types import SimpleNamespace

import gradio as gr

from core import apikey
from ui import state
from ui.context import BuildContext

_INFO = (
    "Lets scripts (or an AI assistant) control XenoTagger: captioning, Batch, the pipeline, "
    "settings, Review and Tools. Only programs on this PC can reach it, at "
    "`/xtapi/v1/...` on the app's own address (normally `http://127.0.0.1:7901`); with the app running, "
    "[`/xtapi/docs`](/xtapi/docs) lists every route. Details: readme/api.md."
)


def key_status() -> str:
    if state.current_cfg.api_key_hash:
        return "**API key: set.** Every request must send it."
    return "**API key: none.** Any program on this PC can use the API."


def collect_settings(api_enabled, new_key, remove_key, api_allow_settings, api_allow_downloads) -> dict:
    updates = dict(api_enabled=bool(api_enabled), api_allow_settings=bool(api_allow_settings),
                   api_allow_downloads=bool(api_allow_downloads))
    new_key = (new_key or "").strip()
    current = state.current_cfg.api_key_hash
    if remove_key:  # wins over the box
        updates["api_key_hash"] = ""
    elif new_key and not (current and apikey.verify(new_key, current)):  # the same key again: keep its hash
        updates["api_key_hash"] = apikey.hash_key(new_key)
    return updates


def after_save() -> tuple:
    """After every Save (ui.tab_settings): the new-key box emptied (the key
    is saved - and copied, the box's info says so), "Remove" unticked, the
    status line fresh."""
    return "", False, key_status()


def load_values(cfg) -> tuple:
    return (cfg.api_enabled, "", False, cfg.api_allow_settings, cfg.api_allow_downloads)


def build(ctx: BuildContext):
    cfg = state.current_cfg
    with gr.Tab("API", id="api-settings") as api_settings_tab:
        gr.Markdown(_INFO)
        api_enabled = gr.Checkbox(label="Enable API (requires app restart)", value=cfg.api_enabled)
        status = gr.Markdown(key_status())
        with gr.Row():
            new_key = gr.Textbox(
                label="New API key", value="", scale=4,
                info="Type one or click Generate, then Save. Only a hash of it is stored - copy it into "
                     "your scripts now, it can't be shown again. Requests send it as \"Authorization: "
                     "Bearer <key>\" or \"X-API-Key: <key>\". Applies on Save.",
            )
            generate_btn = gr.Button("Generate key", scale=1)
        remove_key = gr.Checkbox(label="Remove the key on Save (any program on this PC can then use the API)",
                                 value=False)
        with gr.Group():
            api_allow_settings = gr.Checkbox(
                label="Allow changing settings through the API",
                info="Off: the API runs with the saved settings (start the pipeline, caption, Review, "
                     "Tools) but can't change them or the active model. Applies on Save. The API "
                     "settings on this page can never be changed through the API.",
                value=cfg.api_allow_settings,
            )
            api_allow_downloads = gr.Checkbox(
                label="Allow model downloads through the API",
                info="Off: the API can list the models but not download any. Applies on Save.",
                value=cfg.api_allow_downloads,
            )

        generate_btn.click(apikey.generate, [], [new_key])

    # "set"/"none" follows a Save within one tick.
    ctx.on_tick(key_status, [], [status])
    ctx.on_load(key_status, [], [status])

    return SimpleNamespace(
        tab=api_settings_tab,
        tab_label="API",
        tab_id="api-settings",
        gated=False,
        save_inputs=[api_enabled, new_key, remove_key, api_allow_settings, api_allow_downloads],
        after_save=(after_save, [new_key, remove_key, status]),
    )
