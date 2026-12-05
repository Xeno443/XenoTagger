"""Settings -> Debug."""

from __future__ import annotations

from types import SimpleNamespace

import gradio as gr

from ui import state
from ui.context import BuildContext
from ui.tab_debuglog import PY_LOG_PATH


def collect_settings(debug_tab_enabled, debug_extended_logging) -> dict:
    return dict(debug_tab_enabled=bool(debug_tab_enabled), debug_extended_logging=bool(debug_extended_logging))


def load_values(cfg) -> tuple:
    return (cfg.debug_tab_enabled, cfg.debug_extended_logging)


def build(ctx: BuildContext):
    cfg = state.current_cfg
    # id="debug-settings" - the one never-gated sub-tab, where entering
    # Settings lands during a caption job (ui.tab_settings'
    # _settings_subtab_entry_ui): unlike the other sub-tabs (all disabled
    # while a caption is running - see _settings_gating_ui), nothing here
    # affects a running caption, so there's never a reason to gate it.
    with gr.Tab("Debug", id="debug-settings") as debug_settings_tab:
        with gr.Group():
            debug_tab_enabled = gr.Checkbox(
                label="Enable Debuglog tab (requires app restart)",
                value=cfg.debug_tab_enabled,
            )
            # Applied on Save (ui.tab_settings._save), no restart.
            debug_extended_logging = gr.Checkbox(
                label="Extended logging",
                info=(
                    f"The app always logs to {PY_LOG_PATH.relative_to(PY_LOG_PATH.parents[2])}: settings, "
                    "what ran with which parameters, results and batch averages. Extended logging adds "
                    "the details: full prompts, token and context use, llama-server timings, what a "
                    "thinking model reasoned. Applies on Save."
                ),
                value=cfg.debug_extended_logging,
            )

    return SimpleNamespace(
        tab=debug_settings_tab,
        tab_label="Debug",
        tab_id="debug-settings",
        gated=False,
        save_inputs=[debug_tab_enabled, debug_extended_logging],
    )
