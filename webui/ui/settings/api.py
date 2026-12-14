"""Settings -> API: the remote-control API's switch and optional key
(webui/api), both read at app launch - Restart app applies them - and the
two safety switches "Allow changing settings" and "Allow model downloads"
(apply on Save). Never gated: nothing here touches a running job."""

from __future__ import annotations

from types import SimpleNamespace

import gradio as gr

from ui import state
from ui.context import BuildContext

_INFO = (
    "Lets scripts (or an AI assistant) control XenoTagger: captioning, Batch, the pipeline, "
    "settings, Review and Tools. Only programs on this PC can reach it, at "
    "`/xtapi/v1/...` on the app's own address (normally `http://127.0.0.1:7901`); with the app running, "
    "[`/xtapi/docs`](/xtapi/docs) lists every route. Details: readme/api.md."
)


def collect_settings(api_enabled, api_key, api_allow_settings, api_allow_downloads) -> dict:
    return dict(api_enabled=bool(api_enabled), api_key=(api_key or "").strip(),
                api_allow_settings=bool(api_allow_settings), api_allow_downloads=bool(api_allow_downloads))


def load_values(cfg) -> tuple:
    return (cfg.api_enabled, cfg.api_key, cfg.api_allow_settings, cfg.api_allow_downloads)


def build(ctx: BuildContext):
    cfg = state.current_cfg
    with gr.Tab("API", id="api-settings") as api_settings_tab:
        gr.Markdown(_INFO)
        with gr.Group():
            api_enabled = gr.Checkbox(label="Enable API (requires app restart)", value=cfg.api_enabled)
            api_key = gr.Textbox(
                label="API key (requires app restart)", value=cfg.api_key, type="password",
                info="Optional. Set, every request must send it as \"Authorization: Bearer <key>\" "
                     "or \"X-API-Key: <key>\". Empty: any program on this PC can use the API.",
            )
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

    return SimpleNamespace(
        tab=api_settings_tab,
        tab_label="API",
        tab_id="api-settings",
        gated=False,
        save_inputs=[api_enabled, api_key, api_allow_settings, api_allow_downloads],
    )
