"""Remote-control API: JSON routes under /xtapi/v1 on the UI's own port,
so a script (or Claude) can drive XenoTagger the way the UI does. Off by
default; Settings -> API turns it on (cfg.api_enabled, read at app launch -
the routes exist only after a restart). Route reference: /xtapi/docs (the
server builds it), user manual: readme/api.md.

Like sd-webui/Forge's --api: the routes are a FastAPI sub-app mounted on
the app Gradio runs (app.main, after launch). Gradio's own auto-API mirrors
the UI's handlers (States, gr.render) and isn't usable for this.

A thin layer, like cli.py: every route calls what the UI calls - core.*
for the work, ui.operation for the one-job-at-a-time lock, ui.state for the
saved settings, ui.tab_tools' TOOLS for the Tools. Nothing here is new
captioning logic; when the UI's behavior changes, the API follows by
itself.

Layering: app -> api -> ui -> backends -> core. Only app imports api;
nothing in ui, backends or core imports it.

Rules (the module docstrings have the details):
  - One job at a time, shared with the UI: a caption or Tools run while
    another job runs is refused (409) - no queue. An API job shows in the
    status bar and the tabs' Run buttons like a UI job, and the matching
    tab's Interrupt works on it (API single = "single", caption-file =
    "review", batch = "batch").
  - The pipeline is started only by an explicit pipeline/start call, never
    as a side effect of a caption call.
  - This machine only (Gradio binds 127.0.0.1), and api.server.guard
    refuses requests whose Host isn't local (DNS rebinding) or that come
    from a web page on another origin (a site open in the browser sending
    commands). Optional key (stored as a hash, cfg.api_key_hash). A rate limit answers 429 to a
    caller sending more than a few requests per second.

Modules:
  - server: the sub-app, the guard (key, origin, rate limit), mount().
  - accesslog: one INFO line per call (who, what, outcome), the request
    and response at DEBUG - without image data or the key.
  - jobs: running caption jobs under the operation lock (single image,
    one file, the background batch and its progress).
  - routes: the endpoints and their request/response shapes.
"""
