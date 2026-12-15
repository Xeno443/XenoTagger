"""The API's endpoints (mounted at /xtapi, so these are /xtapi/v1/...).

Each one does what the matching UI control does, through the same code:
  - status: version, pipeline state (lights, crashed backends, "restart to
    apply"), the running job, what the saved settings would run.
  - pipeline/start|stop|restart: Settings -> Pipeline's buttons. Start uses
    the saved settings. Refused while a job runs. They return when done
    (a llama model can take a minute to load).
  - caption: the Single tab (path or base64 upload, optional tags and
    trigger) - nothing written, the pieces and wolf.txt text come back.
  - caption-file: Review's Recaption on an image on disk (mode "redo",
    trigger kept) or mode "missing" - writes the json and wolf.txt.
  - batch (POST starts, GET progress/result): the Batch tab. Runs in the
    background; poll GET /v1/batch?since=<results you have>.
  - interrupt: the running job's Interrupt (second call stops the pipeline).
  - settings (GET all, POST some - POST and models/active only with
    cfg.api_allow_settings, read per request; the api_* keys never): the
    saved settings, like Save settings
    - a started pipeline keeps the ones it started with ("restart the
    pipeline to apply"); a few keys need an app restart
    (config.APP_RESTART_KEYS). Refused while a job runs. The open UI page
    shows the new values after a reload.
  - models (GET), models/active, models/download, downloads: the Models tab.
  - review/scan, review/image (GET, POST): the Review tab - statuses, one
    image's pieces, saving edits.
  - tools/scan, tools/{name}: the Tools tab. apply=false (the default) is
    the dry run - its summary is what the confirm popup shows; apply=true
    runs it. "Make a backup first!" applies here too.

Paths are paths on this machine, as typed into the UI.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import importlib
import logging
from dataclasses import asdict, replace
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api import jobs
from backends import BACKENDS
from core import config as config_mod
from core import logsetup, pipeline, review, tools
from core.batch import IMAGE_EXTENSIONS, find_images, name_conflicts
from ui import pipeline_status, state
from ui.downloads_queue import download_enqueue, download_snapshot
from ui.notify import notify_later
from ui.operation import current_operation, operation_blocked_by, operation_end, operation_lock, operation_try_start
from ui.tab_tools import TOOLS

log = logging.getLogger("app.api")

router = APIRouter(prefix="/v1")


def _fail(exc: jobs.JobError):
    raise HTTPException(exc.status, str(exc)) from exc


def _not_busy() -> None:
    if blocked := operation_blocked_by():
        raise HTTPException(409, jobs.busy(blocked))


def _path(text: str, what: str = "path") -> Path:
    text = (text or "").strip().strip('"')
    if not text:
        raise HTTPException(400, f"{what} is empty.")
    return Path(text)


def _plan_info(plan: pipeline.Plan) -> dict:
    return {
        "steps": [{"piece": s.piece, "backend": s.backend.id, "label": s.label, "uses_tags": s.uses_tags}
                  for s in plan.steps],
        "tags_from_json": plan.tags_from_json,
        "required_pieces": plan.required_pieces,
        "problems": list(plan.problems),
    }


# ------------------------------------------------------------------ status

@router.get("/status")
def get_status():
    """Version, pipeline (state, lights per backend, crashed backends,
    restart_needed, the running plan), the running job, what the saved
    settings would run (saved_plan, with any problems that stop a start)."""
    snap = pipeline_status.refresh()
    st = pipeline.status()
    with operation_lock:
        op = current_operation()
        job = None if op is None else {
            "kind": op.kind, "label": op.label, "stopping": op.stop_requested, "aborting": op.abort_requested,
        }
    running = st.plan if st.state == "started" else None
    return {
        "version": config_mod.app_version(),
        "pipeline": {
            "state": st.state, "message": st.message, "usable": snap.usable, "not_ready": snap.not_ready,
            "restart_needed": snap.restart_needed, "lights": snap.lights,
            "running": None if running is None else {**_plan_info(running), "models": running.models},
        },
        "job": job,
        "saved_plan": _plan_info(pipeline.make_plan(state.current_cfg, BACKENDS)),
    }


# ------------------------------------------------------------------ pipeline

def _progress(gen) -> dict:
    messages, final = [], None
    for p in gen:
        messages.append(p.message)
        final = p
    pipeline_status.refresh()
    return {"ok": bool(final and final.ok), "message": final.message if final else "", "messages": messages}


@router.post("/pipeline/start")
def pipeline_start():
    """Starts the pipeline with the saved settings. ok false: why not
    (problems in the settings, a model that didn't load)."""
    _not_busy()
    log.debug("API: pipeline start")
    return _progress(pipeline.start_pipeline(state.current_cfg, BACKENDS))


@router.post("/pipeline/stop")
def pipeline_stop():
    _not_busy()
    log.debug("API: pipeline stop")
    return _progress(pipeline.stop_pipeline())


@router.post("/pipeline/restart")
def pipeline_restart():
    """Stop, then start with the saved settings - applies changed settings.
    Settings that can't start (the saved plan's problems) are refused
    first (409), so the running pipeline isn't stopped for nothing."""
    _not_busy()
    if problems := pipeline.make_plan(state.current_cfg, BACKENDS).problems:
        raise HTTPException(409, "Not restarted - the saved settings can't start: " + " ".join(problems))
    log.debug("API: pipeline restart")
    stopped = _progress(pipeline.stop_pipeline())
    started = _progress(pipeline.start_pipeline(state.current_cfg, BACKENDS))
    return {**started, "messages": stopped["messages"] + started["messages"]}


# ------------------------------------------------------------------ captioning

class CaptionRequest(BaseModel):
    image_path: Optional[str] = Field(None, description="An image on this machine. Or image_base64.")
    image_base64: Optional[str] = Field(None, description="The image file's bytes, base64 (a data: URL works too).")
    tags: Optional[str] = Field(None, description="Comma-separated tags: used instead of the tagger's (like "
                                                  "Single's tags box). Needed when the tagger isn't set to Run.")
    trigger: str = Field("", description="Trigger word for the returned text.")


@router.post("/caption")
def caption(req: CaptionRequest):
    """One image through the started pipeline, like the Single tab - writes
    nothing. status "failed": some step failed, the pieces that worked are
    there. Blocks until done."""
    if bool(req.image_path) == bool(req.image_base64):
        raise HTTPException(400, "Send image_path or image_base64 (one of them).")
    if req.image_base64:
        data = req.image_base64.split(",", 1)[1] if req.image_base64.startswith("data:") else req.image_base64
        data = "".join(data.split())  # MIME-style base64 has line breaks
        try:
            image = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(400, "image_base64 isn't valid base64.") from None
        if not image:
            raise HTTPException(400, "image_base64 is empty.")
    else:
        image = _path(req.image_path, "image_path")
        if not image.is_file():
            raise HTTPException(404, f"No such image: {image}")
    try:
        out = jobs.caption_image(image, req.tags, req.trigger.strip())
    except jobs.JobError as exc:
        _fail(exc)
    return asdict(out)


class CaptionFileRequest(BaseModel):
    image_path: str
    mode: str = Field("redo", description="redo: remake the pipeline's pieces, keep the others (Review's "
                                          "Recaption). missing: only make what the json doesn't have.")
    trigger_word: Optional[str] = Field(None, description="Left out: keep the image's trigger (the saved "
                                                          "default if it has none). Given: as Batch's field.")


@router.post("/caption-file")
def caption_file(req: CaptionFileRequest):
    """One image on disk, like Review's Recaption: writes wolf.xtag.json
    and wolf.txt (no wolf.txt when a step failed or the Output settings
    make nothing). Own captions and unreadable jsons are refused (409)."""
    try:
        out = jobs.caption_file(_path(req.image_path, "image_path"), req.mode, req.trigger_word)
    except jobs.JobError as exc:
        _fail(exc)
    return asdict(out)


class BatchRequest(BaseModel):
    directory: str
    mode: str = Field("missing", description="missing: only add what's missing. redo: redo the pipeline's "
                                             "pieces, keep the others.")
    trigger_word: Optional[str] = Field(None, description="Left out: the saved default trigger word. \"\": "
                                                          "keep each image's (missing) or remove it (redo).")


@router.post("/batch", status_code=202)
def batch_start(req: BatchRequest):
    """Starts a batch in the background and returns its state at once."""
    try:
        return jobs.start_batch(_path(req.directory, "directory"), req.mode, req.trigger_word)
    except jobs.JobError as exc:
        _fail(exc)


@router.get("/batch")
def batch_get(since: int = 0):
    """The running or last batch: state running/done/stopped/error,
    counts, the current image and step, and the per-image results from
    index `since` on. 404 before the first batch."""
    data = jobs.batch_state(max(0, since))
    if data is None:
        raise HTTPException(404, "No batch has run through the API since the app started.")
    return data


@router.post("/interrupt")
def interrupt():
    """result: "stopping" (soft stop asked), "aborting" (second call - the
    pipeline is stopped), "idle" (nothing runs), "tools" (a Tools run - it
    can't be interrupted, it's quick)."""
    return {"result": jobs.interrupt()}


# ------------------------------------------------------------------ settings

# The API's own settings (Settings -> API) - never changed through the API.
API_KEYS = ("api_enabled", "api_key_hash", "api_allow_settings", "api_allow_downloads", "api_allow_install",
            "api_listen", "api_https")
SETTINGS_OFF = ("Changing settings through the API is off - check \"Allow changing settings through the "
                "API\" in Settings -> API.")
DOWNLOADS_OFF = ("Model downloads through the API are off - check \"Allow model downloads through the API\" "
                 "in Settings -> API.")


def _settings_allowed() -> None:
    if not state.current_cfg.api_allow_settings:
        raise HTTPException(403, SETTINGS_OFF)


def _pipeline_problems(values: dict) -> list[str]:
    """What the Pipeline page's fields allow for the two keys it builds
    from checkboxes and variant rows (config.check_updates checks the
    rest): known backend ids, and variant lists of {name, on, value}.
    Variant names are checked where the page checks them - at start
    (make_plan's problems, shown in status's saved_plan)."""
    problems = []
    ids = [b.id for b in BACKENDS]
    run = values.get("pipeline_run")
    if run is not None and (any(r not in ids for r in run) or len(set(run)) != len(run)):
        problems.append(f"pipeline_run: backend ids from {', '.join(ids)}, each once.")
    variants = values.get("pipeline_variants")
    if variants is not None:
        with_variants = [b.id for b in BACKENDS if b.variant_label]
        for backend_id, rows in variants.items():
            if backend_id not in with_variants:
                problems.append(f"pipeline_variants: only {', '.join(with_variants)} have variants.")
            elif not isinstance(rows, list) or not all(
                    isinstance(r, dict) and set(r) == {"name", "on", "value"} and isinstance(r["name"], str)
                    and isinstance(r["on"], bool) and isinstance(r["value"], str) for r in rows):
                problems.append(f"pipeline_variants.{backend_id}: a list of "
                                "{\"name\": str, \"on\": bool, \"value\": str}.")
    return problems


@router.get("/settings")
def settings_get():
    """Every saved setting (settings.json's keys); api_key_hash shows only
    whether one is set ("***")."""
    data = asdict(state.current_cfg)
    for key in config_mod.SECRET_KEYS:
        data[key] = "***" if data[key] else ""
    return data


@router.post("/settings")
def settings_set(values: dict):
    """Changes the given settings and saves them, like Save settings. Body:
    {"key": value, ...} with keys and value types as GET returns them.
    Only values the Settings page allows (core.config.LIMITS and
    check_updates); nothing is saved if one is wrong (400). Only with
    "Allow changing settings through the API" on (403 otherwise). The api_*
    settings can't be changed here (sending their current value is fine,
    so GET -> edit -> POST works)."""
    _settings_allowed()
    shown = settings_get()  # what GET returns - api_key masked
    if own := [k for k in values if k in API_KEYS and values[k] != shown[k]]:
        raise HTTPException(403, f"{', '.join(own)} can only be changed in Settings -> API.")
    values = {k: v for k, v in values.items() if k not in API_KEYS}
    _, problems = config_mod.check_updates(state.current_cfg, values)
    problems += [] if problems else _pipeline_problems(values)
    if problems:
        raise HTTPException(400, " ".join(problems))
    with operation_lock:
        _not_busy()
        with state.config_lock:
            old = state.current_cfg
            submitted, problems = config_mod.check_updates(old, values)  # again: the config may have changed meanwhile
            if submitted is None:
                raise HTTPException(400, " ".join(problems))
            # save() returns what it wrote - variant names cleaned, as on Save settings.
            state.current_cfg = new = config_mod.save(submitted)
    renamed = [
        {"backend": backend_id, "from": a["name"], "to": b["name"]}
        for backend_id, rows in submitted.pipeline_variants.items()
        for a, b in zip(rows if isinstance(rows, list) else [], new.pipeline_variants.get(backend_id, []))
        if isinstance(a, dict) and isinstance(b, dict) and a.get("name") != b.get("name")
    ]
    logsetup.set_extended(new.debug_extended_logging)
    changed = [f.name for f in dataclasses.fields(new) if getattr(old, f.name) != getattr(new, f.name)]
    if changed:
        log.info("API: settings saved: %s", logsetup.changed_settings(old, new))
        notify_later("Settings changed through the API - reload the page to see them.", level="info")
    if renamed:
        log.info("API: variant names adjusted: %s", ", ".join(f"{r['from']} -> {r['to']}" for r in renamed))
    snap = pipeline_status.refresh()
    return {
        "changed": changed,
        "restart_pipeline_needed": snap.restart_needed,
        "restart_app_needed": [k for k in changed if k in config_mod.APP_RESTART_KEYS],
        # Variant names config.save made valid ("My Variant" -> "my_variant").
        "renamed_variants": renamed,
        # What would stop a start with these settings - saved anyway, as on
        # the Pipeline page, which shows them too.
        "plan_problems": list(pipeline.make_plan(new, BACKENDS).problems),
    }


# ------------------------------------------------------------------ models

def _backend(backend_id: str):
    for b in BACKENDS:
        if b.id == backend_id:
            return b
    raise HTTPException(404, f"No backend \"{backend_id}\" ({', '.join(b.id for b in BACKENDS)}).")


@router.get("/models")
def models_get():
    """Every backend's model rows, as on the Models tab, with each row's
    options (llama: Quant, mmproj - pass their values in that order as
    "values" to models/active or models/download; empty for the default)."""
    cfg = state.current_cfg
    out = {}
    for b in BACKENDS:
        if not b.has_models:
            continue
        rows = []
        for row in b.list_models(cfg):
            opts = b.model_options(cfg, row.key)
            rows.append({**asdict(row), "options": [
                {"label": o.label, "choices": [v for _, v in o.choices],
                 "value": _option_default(o)}
                for o in opts]})
        out[b.id] = {"selectable": b.selectable_models, "rows": rows}
    return out


def _option_default(o) -> Optional[str]:
    """A model option's preselected value - the first choice when it has
    none or one that isn't a choice (e.g. "" = auto-pick mmproj), as the
    Models tab's dropdown shows it."""
    values = [v for _, v in o.choices]
    if o.value in values:
        return o.value
    return values[0] if values else None


class ModelRequest(BaseModel):
    backend: str
    key: str = Field(description="The row's key from GET /v1/models.")
    values: Optional[list[Optional[str]]] = Field(None, description="The row's option values, in order. "
                                                                    "Left out: each option's default.")


def _model_values(b, key: str, values: Optional[list]) -> list:
    if key not in {row.key for row in b.list_models(state.current_cfg)}:
        raise HTTPException(404, f"No model \"{key}\" for {b.label} - see GET /v1/models.")
    if values is not None:
        return values
    return [_option_default(o) for o in b.model_options(state.current_cfg, key)]


@router.post("/models/active")
def models_set_active(req: ModelRequest):
    """The Models tab's "Set as active". Saved like a setting - a started
    pipeline keeps its model until restarted. Needs "Allow changing
    settings through the API" (403 otherwise)."""
    _settings_allowed()
    b = _backend(req.backend)
    values = _model_values(b, req.key, req.values)
    if not b.selectable_models:
        raise HTTPException(400, f"{b.label} has one model - nothing to choose.")
    if b.model_downloads(state.current_cfg, req.key, values):
        raise HTTPException(409, "Not downloaded yet - POST /v1/models/download first.")
    if problem := b.set_active_problem(state.current_cfg, req.key, values):
        raise HTTPException(400, problem)
    with operation_lock:
        _not_busy()
        with state.config_lock:
            updates, message = b.set_active(state.current_cfg, req.key, values)
            if updates is not None:
                state.current_cfg = config_mod.save(replace(state.current_cfg, **updates))
    if updates is None:
        raise HTTPException(400, message)
    log.info("API: %s set active: %s", b.id, updates)
    return {"message": message, "restart_pipeline_needed": pipeline_status.refresh().restart_needed}


@router.post("/models/download", status_code=202)
def models_download(req: ModelRequest):
    """Queues what the row still needs (the Models tab's Download). Progress:
    GET /v1/downloads. Only with "Allow model downloads through the API"
    on (403 otherwise)."""
    if not state.current_cfg.api_allow_downloads:
        raise HTTPException(403, DOWNLOADS_OFF)
    b = _backend(req.backend)
    values = _model_values(b, req.key, req.values)
    items = [replace(i, source=b.label) for i in b.model_downloads(state.current_cfg, req.key, values)]
    if not items:
        return {"queued": [], "message": "Already downloaded."}
    added = download_enqueue(items)
    log.info("API: queued for download (%s): %s", b.id, ", ".join(i.label for i in added))
    return {"queued": [i.label for i in added],
            "message": "Queued." if added else "Already queued or downloading."}


@router.get("/downloads")
def downloads_get():
    return download_snapshot()


# ------------------------------------------------------------------ backends (software components)

INSTALL_OFF = ("Installing or removing software components through the API is off - check \"Allow "
               "installing/removing software components through the API\" in Settings -> API.")


def _settings_ui(b):
    """The backend's Settings page module - it holds the install worker the
    Install button uses (install_start/install_status, optional
    install_abort; see backends/llama/settings_ui)."""
    return importlib.import_module(b.settings_ui_module) if b.settings_ui_module else None


@router.get("/backends")
def backends_get():
    """Every backend: whether its software is installed, a running or the
    last install, what's still missing before it can run (setup_problem -
    a model to download, ...), and the choices an install takes (llama:
    the llama.cpp build)."""
    cfg = state.current_cfg
    out = {}
    for b in BACKENDS:
        mod = _settings_ui(b)
        install = mod.install_status() if mod and hasattr(mod, "install_status") else None
        out[b.id] = {"label": b.label, "role": b.role, "setup_problem": b.setup_problem(cfg) or "",
                     "install": install}
    return out


class InstallRequest(BaseModel):
    choice: Optional[str] = Field(None, description="llama: the llama.cpp build (GET /v1/backends' choices); "
                                                    "left out: the installed one, else the default.")


def _installable(backend_id: str):
    if not state.current_cfg.api_allow_install:
        raise HTTPException(403, INSTALL_OFF)
    b = _backend(backend_id)
    mod = _settings_ui(b)
    if mod is None or not hasattr(mod, "install_start"):
        raise HTTPException(404, f"{b.label} has nothing to install.")
    return b, mod


@router.post("/backends/{backend_id}/install", status_code=202)
def backend_install(backend_id: str, req: Optional[InstallRequest] = None):
    """The backend's Install button (Settings -> <backend>): llama.cpp
    (also a reinstall, e.g. another build, like "Reinstall llama.cpp"; not
    while llama-server runs), or Hydra's (only when missing, as on its
    page)/Furrence2's (reinstall allowed) Python packages - several GB
    with torch. Runs in
    the background - progress and result: GET /v1/backends. Models are
    downloads (models/download). Only with "Allow installing/removing
    software components through the API" on; refused while a job runs."""
    b, mod = _installable(backend_id)
    _not_busy()
    choice = req.choice if req else None
    try:
        started, message = mod.install_start(choice)
    except ValueError as exc:  # e.g. an unknown llama.cpp build
        raise HTTPException(400, str(exc)) from None
    if not started:
        raise HTTPException(409, message)
    log.info("API: install of %s started (%s)", b.label, choice or "default")
    return {"message": message, "install": mod.install_status()}


@router.post("/backends/{backend_id}/install/abort")
def backend_install_abort(backend_id: str):
    """Abort Install (llama.cpp only - the Python package installs can't be
    stopped halfway)."""
    b, mod = _installable(backend_id)
    if not hasattr(mod, "install_abort"):
        raise HTTPException(400, f"{b.label}'s install can't be aborted.")
    ok, message = mod.install_abort()
    if not ok:
        raise HTTPException(409, message)
    return {"message": message}


# ------------------------------------------------------------------ review

def _required() -> list[str]:
    return pipeline.make_plan(state.current_cfg, BACKENDS).required_pieces


def _review_load(path: Path) -> tuple[review.Loaded, bool]:
    if path.suffix.lower() not in IMAGE_EXTENSIONS:  # a .txt as the image would become its own caption
        raise HTTPException(400, jobs.NOT_AN_IMAGE.format(name=path.name))
    if not path.is_file():
        raise HTTPException(404, f"No such image: {path}")
    conflict = path in name_conflicts(find_images(path.parent))
    return review.load(path, state.current_cfg, BACKENDS, conflict), conflict


@router.get("/review/scan")
def review_scan(directory: str):
    """Every image in the folder with its Review status (Captioned, Missing
    pieces, Own caption, Error, New) against the saved settings."""
    folder = _path(directory, "directory")
    if not folder.is_dir():
        raise HTTPException(404, f"Not a directory: {folder}")
    return [{"image": i.path.name, "status": i.status, "conflict": i.conflict}
            for i in review.scan(folder, _required())]


@router.get("/review/image")
def review_image(path: str):
    """One image as Review shows it: kind json (trigger, pieces with their
    metadata, issue), own (text = its wolf.txt), broken/conflict
    (read-only, error says why); status, missing pieces, and wolf.txt."""
    image = _path(path)
    loaded, conflict = _review_load(image)
    required = _required()
    texts = {p: d["text"] for p, d in loaded.pieces.items()}
    return {
        "image": str(image), "kind": loaded.kind, "status": review.item_status(image, required, conflict),
        "trigger": loaded.trigger, "pieces": loaded.pieces, "issue": loaded.issue,
        "missing": review.missing(loaded, required), "text": loaded.text, "error": loaded.error,
        "rendered": review.preview(state.current_cfg, BACKENDS, loaded, loaded.trigger, texts),
    }


class ReviewSave(BaseModel):
    path: str
    trigger: Optional[str] = Field(None, description="Left out: unchanged. \"\" or null: removed.")
    pieces: dict[str, Optional[str]] = Field(default_factory=dict, description="piece id -> new text; \"\" or "
                                             "null deletes the piece. Pieces left out stay as they are.")
    text: Optional[str] = Field(None, description="Own caption (no json): the new wolf.txt; \"\" deletes it.")


@router.post("/review/image")
def review_save(req: ReviewSave):
    """Review's Save. A hand-edited piece keeps its metadata and gets
    "edited"; no pieces left = json and wolf.txt deleted."""
    image = _path(req.path)
    loaded, _ = _review_load(image)
    if loaded.kind == "json":
        unknown = [p for p in req.pieces if p not in loaded.pieces]
        if unknown:
            raise HTTPException(400, f"{image.name} has no piece(s) {', '.join(unknown)} "
                                     f"(it has {', '.join(loaded.pieces) or 'none'}).")
        if req.text is not None:
            raise HTTPException(400, f"{image.name} has a caption json - send pieces, not text.")
        trigger = req.trigger if "trigger" in req.model_fields_set else loaded.trigger
        texts = {p: (t if t is not None else "") for p, t in req.pieces.items()}
    elif loaded.kind == "own":
        if req.text is None:
            raise HTTPException(400, f"{image.name} has no caption json - send text (its wolf.txt).")
        trigger, texts = None, {review.OWN_BOX: req.text}
    else:
        raise HTTPException(409, f"{image.name} can't be edited: {loaded.error}")
    result = review.save(image, state.current_cfg, BACKENDS, loaded, trigger, texts)
    if not result.ok:
        raise HTTPException(409, result.message)
    return {"message": result.message}


# ------------------------------------------------------------------ tools

@router.get("/tools/scan")
def tools_scan(folder: str):
    """Scan and fix issues' report: unreadable jsons, images whose last run
    had an issue, name-sharing images, own captions."""
    path, error = tools.check_folder(folder)
    if error:
        raise HTTPException(400, error)
    r = tools.scan(path)
    return {"images": r.images, "broken": [{"json": n, "why": w} for n, w in r.broken],
            "issues": [{"image": n, "issue": i} for n, i in r.issues], "shared": r.shared, "own": r.own}


class ToolRequest(BaseModel):
    folder: str
    apply: bool = Field(False, description="false: dry run - what it would do. true: do it.")
    first_is_trigger: bool = Field(False, description="import: the first tag is the trigger word.")
    overwrite: bool = Field(False, description="import: replace tags already in a json.")
    delete_txt: bool = Field(False, description="import: delete the .txt after importing.")
    new_trigger: str = Field("", description="rerender: becomes every image's trigger first.")
    which: str = Field(tools.EVERYTHING_ELSE, description="remove: a piece id, or \"*not-made*\" = every piece "
                                                          "the saved settings don't make.")


_TOOL_OPTIONS = {
    "import": lambda r: (r.first_is_trigger, r.overwrite, r.delete_txt),
    "rerender": lambda r: (r.new_trigger,),
    "remove": lambda r: (r.which,),
    "broken": lambda r: (),
    "handon": lambda r: (),
}


@router.post("/tools/{name}")
def tools_run(name: str, req: ToolRequest):
    """name: import (Import captions), rerender (Rewrite .txt files), remove
    (Remove pieces), broken (Delete unreadable jsons), handon (Hand on a
    dataset). Returns the counts and the summary the UI shows."""
    if name not in TOOLS:
        raise HTTPException(404, f"No tool \"{name}\" ({', '.join(TOOLS)}).")
    tool, options = TOOLS[name], _TOOL_OPTIONS[name](req)
    folder, error = tools.check_folder(req.folder)
    if error:
        raise HTTPException(400, error)
    if req.apply:
        if blocked := operation_try_start("tools", f"Tools: {tool.title} (API)"):
            raise HTTPException(409, jobs.busy(blocked))
        try:
            result = tool.run(folder, True, *options)
        finally:
            operation_end()
    else:
        _not_busy()
        result = tool.run(folder, False, *options)
    if isinstance(result, str):
        raise HTTPException(400, result)
    summary = tool.summary(folder, result, dry=not req.apply, options=options)
    if req.apply:
        log.info("API: Tools: %s in %s (%s) - %s", tool.title, folder, tool.describe(options), summary.replace("\n", " | "))
    return {"applied": req.apply, "changed": result.changed, "skipped": dict(result.skipped),
            "failed": [{"file": n, "error": e} for n, e in result.failed], "notes": dict(result.notes),
            "summary": summary}
