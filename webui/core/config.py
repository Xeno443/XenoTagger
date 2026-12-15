"""Persistent app settings: the AppConfig dataclass, and load()/save() for
its on-disk JSON form.

This is the single source of truth for every tunable knob in the app -
server connection, model selection, image preprocessing, generation
parameters, captioning defaults, and debug logging - and it's shared
verbatim by both entry points: the Gradio GUI (app.py, which keeps one
AppConfig in its module-level `current_cfg` and reassigns it wholesale on
Save rather than mutating fields in place) and the headless CLI (cli.py,
which loads it once per invocation and applies its own argparse overrides
on top). Neither entry point subclasses or extends this - a setting that
should apply to both always belongs here, not duplicated in either caller.

load() merges whatever's on disk over the dataclass's own defaults field
by field (unknown keys in an old/newer settings.json are ignored rather
than erroring, and any field missing from the file just keeps its
built-in default) - this is what lets a new field get added here with a
sensible default and have every existing user's settings.json keep
working unmodified, without a migration step. This module does no
locking of its own; concurrent access to the loaded AppConfig instance
(e.g. a running batch vs. a Settings save from another tab) is the
caller's responsibility - see app.py's `_session_lock`/`_operation_lock`.

A few defaults are deliberate, not arbitrary - see the inline comments
above each field, e.g. `temperature` (0.3, not the more "obvious" 0.0:
fully greedy decoding was found to reliably lock in both repetition loops
and borderline-abliterated-model refusals, since there's then no chance
to sample around a bad top token) and `resize_enabled`/`snap_enabled`
(oversized source images were found to burn most of the context window on
the image alone before any completion budget was left).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

log = logging.getLogger(__name__)

WEBUI_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = WEBUI_DIR.parent
SETTINGS_PATH = WEBUI_DIR / "config" / "settings.json"
DEFAULT_TAG_VOCAB_PATH = str(WEBUI_DIR / "tags" / "e621.csv")
# Shared by every backend that keeps model files on disk (llama's GGUF
# folders, Hydra's RedRocket-Hydra/ folder, ...) - gitignored. Lives here,
# not in a backend, so no backend has to import another one for it.
MODELS_DIR = WEBUI_DIR / "models"

APP_VERSION = "0.11.0-dev"


def app_version() -> str:
    """APP_VERSION, with the current commit's short hash appended when
    running from a git checkout - read directly from .git/HEAD, no git
    binary required. Silently falls back to just the bare version for a
    ZIP download (no .git at all) or any other reason it can't be read
    (e.g. a repacked ref with no loose file left under .git/refs)."""
    try:
        ref = (ROOT_DIR / ".git" / "HEAD").read_text(encoding="utf-8").strip()
        commit = (
            (ROOT_DIR / ".git" / ref[5:].strip()).read_text(encoding="utf-8").strip()
            if ref.startswith("ref:") else ref
        )
        return f"v{APP_VERSION} ({commit[:7]})" if commit else f"v{APP_VERSION}"
    except OSError:
        return f"v{APP_VERSION}"

# SFW-only variant, kept for reference - testing showed the NSFW-inclusive
# default below doesn't affect captions of SFW images (the added sentence
# is simply a no-op when there's no nudity/sexual content to describe).
# DEFAULT_PROMPT = (
#     "Describe this image in a single detailed paragraph, written in natural "
#     "language, suitable as a caption for LoRA training. Mention subject, "
#     "pose, clothing, setting, lighting and style. Do not use markdown."
# )
DEFAULT_PROMPT = (
    "Describe this image in a single detailed paragraph, written in natural "
    "language, suitable as a caption for LoRA training. Mention subject, "
    "pose, clothing, setting, lighting and style. Do not use markdown. "
    "Describe nudity, anatomy, and sexual acts factually and explicitly, "
    "without censoring or euphemism."
)

# Shown as the Markdown note at the top of the Models tab (ui/tab_models.py). Not an
# AppConfig field - it's not per-user/persisted state, just UI copy kept
# here so it can be edited without hunting through the Gradio layout
# code. Each backend's own notes (Backend.models_help) follow it as a list.
MODELS_TAB_INTRO = (
    "Every backend's models in one list - the Backend column says whose a "
    "row is, and Show filters by it. Click a row to see its details; "
    "if anything it needs isn't on disk yet, the button below turns into "
    "\"Download\", which queues it in the background (in any server mode). "
    "\"Abort all downloads\" stops whatever's in flight and clears the "
    "rest of the queue. A ★ marks the model each backend uses right now."
)

# Shown as the Markdown note at the top of Settings -> Llama (backends/llama/settings_ui.py).
# Same rationale/placement as MODELS_TAB_INTRO above - UI copy, not
# per-user state, kept here so it's editable without hunting through the
# Gradio layout code.
LLAMA_TAB_INTRO = (
    "Choose how this app talks to llama-server: **Managed** - the pipeline "
    "starts and stops a local llama-server for you (install it below if "
    "it isn't yet, then pick a model on the Models tab); **External** "
    "just connects to a llama-server you're running yourself, anywhere. "
    "Prompts are set per variant in Settings -> Pipeline."
)


@dataclass
class AppConfig:
    # Server management: "managed" (start our own if none is running,
    # connect to an existing one otherwise - always on 127.0.0.1, see
    # core.server.MANAGED_HOST) or "external" (never manage a process,
    # always talk to external_url, which may point anywhere).
    server_mode: str = "managed"
    server_port: int = 8901
    external_url: str = "http://127.0.0.1:8080"

    # Model selection: "<folder>/<file stem>" of a ModelVariant/MmprojVariant
    # from core.models. Empty mmproj_name means auto-pick the largest mmproj
    # in the selected model's own folder.
    model_name: str = ""
    mmproj_name: str = ""
    # llama-server accepts an exact number, "auto" (fit to free VRAM at
    # startup - its own default), or "all". Kept as a free-form string here
    # so all three forms pass straight through to -ngl.
    n_gpu_layers: str = "auto"
    # 4096 (the old default) plus max_tokens below, in full - not just the
    # 1024-token delta between the old and new max_tokens - so there's the
    # same margin for the prompt/image tokens as before even if that
    # margin was already tight, rather than assuming it had slack to
    # spare. Real-world testing hit truncated captions at 4096/1024.
    context_size: int = 6144
    extra_server_args: str = ""

    # Downscale images (in memory, before base64-encoding - never touches
    # the file on disk) to at most this many megapixels before sending them
    # to the vision model. Vision encoders tokenize proportionally to input
    # resolution, so an oversized source image can burn most of the context
    # window on the image alone, starving the actual completion.
    resize_enabled: bool = True
    resize_target_mp: float = 1.0
    # Snap both output dimensions to a multiple of this value - the shorter
    # side by resizing, the longer side by center-cropping the excess
    # rather than stretching it. What SDXL and similar trainers expect
    # (typically 64). Only applies when resize_enabled and a resize
    # actually happens.
    snap_enabled: bool = True
    snap_multiple: int = 64

    # Generation settings. prompt_template is no longer edited anywhere:
    # it's only the prompt of llama's "default" variant when
    # pipeline_variants has none for llama yet (core.pipeline).
    prompt_template: str = DEFAULT_PROMPT
    # Low but not 0.0 - greedy (temp=0.0) decoding deterministically locks
    # in a bad top token every time (a repetition loop, a borderline
    # refusal on an imperfectly abliterated model), with no chance of
    # sampling around it. Captioning is still a grounded/factual task
    # though, so this stays well below creative-writing temperatures.
    temperature: float = 0.3
    top_p: float = 0.9
    # llama-server's repeat_penalty (penalizes tokens repeated within the
    # last 64), sent only when on. A general tool against a caption that
    # repeats itself until Max tokens cuts it off. Off by default: it also
    # nudges legitimately repeated words. (Gemma 4 26B-A4B's cut-offs that
    # first looked like loops were its hidden thinking - see llama_thinking;
    # with thinking off it ran clean without this, 2026-12-05.)
    repeat_penalty_on: bool = False
    repeat_penalty: float = 1.1
    # Whether a model with a thinking mode (Gemma 4, ...) may reason before
    # it answers - sent as chat_template_kwargs.enable_thinking on every
    # request. Off: newer llama.cpp builds switch thinking on by default,
    # and in the 2026-12-05 prod test about 80% of every caption's tokens
    # went to thinking (word counting, drafts); Gemma 4 26B-A4B ran out of
    # Max tokens before writing any caption. Models without a thinking
    # mode ignore it.
    llama_thinking: bool = False
    # Room for a caption, plus the thinking when llama_thinking is on.
    # Real-world testing hit truncated captions at the old default (1024) -
    # see context_size above, sized to match.
    max_tokens: int = 2048
    # How long to wait for a single captioning request before giving up.
    # Slow hardware, a big prompt/context, or a reasoning model can all
    # push real generation time well past a short default.
    request_timeout: int = 300

    # Captioning output. trigger_word is edited in Settings -> Pipeline's
    # Output box and prefills the Single/Batch trigger fields.
    trigger_word: str = ""

    # The Debuglog tab (a live view of logs/app.log and llama-server's
    # output). logs/app.log itself is always written. Takes effect on next
    # app restart - it changes the UI structure.
    debug_tab_enabled: bool = False
    # Extended logging: DEBUG detail in logs/app.log (prompts, token and
    # context use, timings, a thinking model's reasoning) instead of just
    # parameters, results and averages - see core.logsetup. Applied on Save.
    debug_extended_logging: bool = False

    # Hydra 3.5 (RedRocket) e621 tagger - backends.hydra. Whether it runs
    # is pipeline_run; loading it is start_pipeline's job.
    # "cuda" or "cpu" - falls back to cpu with a logged warning if CUDA
    # isn't actually available. Baked into the loaded model's tensors, so
    # it takes effect on the next pipeline start.
    hydra_device: str = "cuda"
    # Calibration metric string, upstream's own CLI default (see
    # hydra/classification.py's parse_metric). Cheap to recompute, so this
    # (and the three settings below) apply on the very next caption with
    # no reload needed.
    hydra_metric: str = "f0.5@0.1"
    hydra_implications: str = "remove"
    hydra_exclude_categories: str = "artist copyright meta rating lore"  # space-separated - irrelevant for LoRA tagging
    hydra_exclude_tags: str = ""  # space-separated
    hydra_max_tags: int = 0  # 0 = no cap, else keep only the top-N by probability

    # Tag vocabulary for Review's tag editor (core.tag_vocab) - deliberately
    # the full e621 tag space, not limited to Hydra's own (much smaller)
    # label set, so a tag neither model caught can still be hand-added with
    # autocomplete. Empty path just means no autocomplete/no alias
    # resolution - the tag editor still works as a plain free-entry field.
    # Baked into the page at process launch (see tag_vocab.build_autocomplete_head)
    # - changing this takes effect on next restart, not on Save.
    hydra_tag_vocab_path: str = DEFAULT_TAG_VOCAB_PATH

    # Furrence2's "length: N" prompt value (roughly words) is
    # clamp(60 + 2 * prompt tags, min, max) - see backends/furrence2/
    # worker.py. Chosen by testing (_reference/furrence2-test/FINDINGS.md):
    # below 150 it under-describes images Hydra has few tags for, above
    # ~200 it pads. min == max gives a fixed length.
    furrence2_length_min: int = 150
    furrence2_length_max: int = 200

    # Caption pipeline (core.pipeline, Settings -> Pipeline). Which
    # backends run, by id - at most one tagger. Every captioner listed
    # writes one caption line per checked variant.
    pipeline_run: list = field(default_factory=lambda: ["llama"])
    # {backend id: [{"name": str, "on": bool, "value": str}, ...]} for
    # captioners with variants (Backend.variant_label; llama: value is the
    # prompt). A backend missing here gets one "default" variant from
    # Backend.default_variant_value (llama: prompt_template).
    pipeline_variants: dict = field(default_factory=dict)
    # Output: the trigger word at the start of every line; tags "own"
    # (their own line), "append" (after every caption, same line) or
    # "none" (only fed to captioners); how tags are written.
    pipeline_trigger_on: bool = True
    pipeline_tags_mode: str = "own"
    pipeline_tag_separator: str = ", "
    pipeline_tag_style: str = "spaces"  # or "underscores"
    pipeline_start_at_launch: bool = False

    # Review's "Save when moving to another image" checkbox, saved as soon
    # as it's clicked (on the Review tab, not Settings). UI-only - not in
    # the pipeline's start-time comparison (see NOT_PIPELINE_KEYS, which
    # also holds the two debug_* keys above).
    review_save_on_move: bool = False

    # Remote-control API (webui/api, Settings -> API): routes under
    # /xtapi/v1 on the UI's own port, this machine only. api_enabled is
    # read at app launch (Restart app). api_key_hash: the key as a salted
    # hash (core.apikey - the key itself is never stored), applies on
    # Save; "" = no key (any program on this PC may call the API), set =
    # every request must send the key ("Authorization: Bearer <key>" or
    # "X-API-Key: <key>").
    api_enabled: bool = False
    api_key_hash: str = ""
    # Safety switch: may the API change the saved settings (POST settings,
    # models/active)? Off: it can only run with what's saved. Applies on
    # Save, no restart. The api_* keys themselves are never changed
    # through the API.
    api_allow_settings: bool = False
    # Safety switch: may the API queue model downloads (models/download)?
    # Applies on Save.
    api_allow_downloads: bool = False
    # Safety switch: may the API install a backend (backends/{id}/install:
    # llama.cpp, Hydra's/Furrence2's Python packages)? Applies on Save.
    api_allow_install: bool = False
    # Network access (read at app launch, app.main): api_listen = the API
    # answers other machines too (only with a key set - without one the
    # app stays on this PC; the web page always stays on this PC);
    # api_https = HTTPS with the self-signed certificate (core.tls).
    # A setting that can't be used falls back to the safer one for that
    # run (this PC only / plain HTTP on this PC) and says why.
    api_listen: bool = False
    api_https: bool = False


# Keys that don't affect a started pipeline - changing one never asks for
# a restart (ui.pipeline_status' restart_needed).
NOT_PIPELINE_KEYS = (
    "review_save_on_move", "debug_tab_enabled", "debug_extended_logging",
    "api_enabled", "api_key_hash", "api_allow_settings", "api_allow_downloads", "api_allow_install", "api_listen", "api_https",
)
# Settings never written to a log (core.logsetup, the API's access log)
# or shown by the API - only whether they're set.
SECRET_KEYS = ("api_key_hash",)
# Keys that only take effect on the next app launch (Restart app).
APP_RESTART_KEYS = ("debug_tab_enabled", "hydra_tag_vocab_path", "api_enabled", "api_listen", "api_https")


# ------------------------------------------------------------------ allowed values

@dataclass(frozen=True)
class Limit:
    """A setting's allowed values: a range (either end None = open) and/or
    a fixed set of choices."""
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple = ()


# The one place for what a setting may hold: the Settings fields take
# their minimum/maximum and choices from here (sliders, number fields,
# radios, dropdowns), and check_updates() - the API's settings check -
# enforces the same. A setting not listed takes any value of its type
# (free text, checkboxes).
LIMITS: dict[str, Limit] = {
    "server_mode": Limit(choices=("managed", "external")),
    "server_port": Limit(1, 65535),
    "context_size": Limit(1, None),
    "temperature": Limit(0.0, 2.0),
    "top_p": Limit(0.0, 1.0),
    "max_tokens": Limit(1, None),
    "repeat_penalty": Limit(1.0, 2.0),
    "request_timeout": Limit(1, None),
    "resize_target_mp": Limit(0.1, 4.0),
    "snap_multiple": Limit(1, None),
    "hydra_device": Limit(choices=("cuda", "cpu")),
    "hydra_implications": Limit(choices=(
        "preserve", "inherit", "constrain", "enforce", "remove",
        "constrain-remove", "enforce-inherit", "enforce-constrain", "enforce-remove", "off",
    )),
    "hydra_max_tags": Limit(0, None),
    "furrence2_length_min": Limit(1, None),
    "furrence2_length_max": Limit(1, None),
    "pipeline_tags_mode": Limit(choices=("own", "append", "none")),
    "pipeline_tag_style": Limit(choices=("spaces", "underscores")),
}
# hydra_metric is "f<confidence>@<threshold>", edited as two sliders.
HYDRA_CONFIDENCE = Limit(0.1, 1.5)
HYDRA_THRESHOLD = Limit(0.0, 0.5)
_HYDRA_METRIC_RE = re.compile(r"f([0-9]*\.?[0-9]+)@([0-9]*\.?[0-9]+)")

# Keys no Settings field edits - the Models tab sets model_name/mmproj_name,
# prompt_template only seeds llama's "default" variant (pipeline_variants).
# check_updates refuses a change to them.
NOT_EDITABLE_KEYS = ("model_name", "mmproj_name", "prompt_template")


def range_kwargs(key: str) -> dict:
    """LIMITS[key]'s range as minimum=/maximum= keywords for a number
    field or slider (the ends that are set)."""
    limit = LIMITS[key]
    return {k: v for k, v in (("minimum", limit.minimum), ("maximum", limit.maximum)) if v is not None}


def hydra_metric_values(metric: str) -> tuple[float, float] | None:
    """(confidence, threshold) of an "f<c>@<t>" metric, or None."""
    if (match := _HYDRA_METRIC_RE.fullmatch(metric.strip())) is not None:
        return float(match.group(1)), float(match.group(2))
    return None


def _in_limit(value, limit: Limit) -> bool:
    if limit.choices:
        return value in limit.choices
    return ((limit.minimum is None or value >= limit.minimum)
            and (limit.maximum is None or value <= limit.maximum))


def _limit_text(limit: Limit) -> str:
    if limit.choices:
        return "one of " + ", ".join(str(c) for c in limit.choices)
    if limit.maximum is None:
        return f"at least {limit.minimum:g}"
    return f"between {limit.minimum:g} and {limit.maximum:g}"


def _type_ok(default, value) -> bool:
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, int):
        return isinstance(value, int) and not isinstance(value, bool)
    if isinstance(default, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, type(default))


def check_updates(cfg: AppConfig, updates: dict) -> tuple[AppConfig | None, list[str]]:
    """Settings changes from outside the Settings page (the API): (the new
    config, []) or (None, the problems). Checks what the Settings fields
    allow: known keys, value types, LIMITS, the hydra_metric format and
    ranges, furrence2's minimum not above its maximum; NOT_EDITABLE_KEYS
    can't be changed. Backend ids and variant lists are checked by the
    caller (it knows the backends). Floats given as whole numbers become
    floats."""
    defaults = asdict(AppConfig())
    problems: list[str] = []
    clean: dict = {}
    for key, value in updates.items():
        if key not in defaults:
            problems.append(f"Unknown setting {key}.")
            continue
        if not _type_ok(defaults[key], value):
            problems.append(f"{key} must be a {type(defaults[key]).__name__}.")
            continue
        if isinstance(defaults[key], float):
            value = float(value)
        if key in NOT_EDITABLE_KEYS and value != getattr(cfg, key):
            problems.append(f"{key} isn't changed here" + (" - set the active model instead." if key != "prompt_template"
                                                           else " - edit pipeline_variants instead."))
            continue
        if (limit := LIMITS.get(key)) and not _in_limit(value, limit):
            problems.append(f"{key} must be {_limit_text(limit)}.")
            continue
        if key == "hydra_metric":
            parsed = hydra_metric_values(value)
            if parsed is None:
                problems.append("hydra_metric must look like f0.5@0.1 (f<confidence>@<threshold>).")
                continue
            if not _in_limit(parsed[0], HYDRA_CONFIDENCE) or not _in_limit(parsed[1], HYDRA_THRESHOLD):
                problems.append(f"hydra_metric: confidence must be {_limit_text(HYDRA_CONFIDENCE)}, "
                                f"threshold {_limit_text(HYDRA_THRESHOLD)}.")
                continue
        clean[key] = value
    if problems:
        return None, problems
    new = replace(cfg, **clean)
    if new.furrence2_length_min > new.furrence2_length_max:
        return None, ["furrence2_length_min can't be above furrence2_length_max."]
    return new, []


def pipeline_relevant(cfg: AppConfig) -> AppConfig:
    """cfg with NOT_PIPELINE_KEYS at their defaults - compare two of these
    to tell whether a started pipeline is out of date."""
    defaults = AppConfig()
    return replace(cfg, **{k: getattr(defaults, k) for k in NOT_PIPELINE_KEYS})


def load() -> AppConfig:
    defaults = asdict(AppConfig())
    if SETTINGS_PATH.exists():
        try:
            on_disk = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            log.debug("Loaded settings from %s", SETTINGS_PATH)
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Could not read %s (%s) - using defaults", SETTINGS_PATH, exc)
            on_disk = {}
        # server_mode was renamed "auto" -> "managed" - an older
        # settings.json predating that rename still says "auto".
        if on_disk.get("server_mode") == "auto":
            on_disk["server_mode"] = "managed"
        # server_host was removed (managed mode now always binds
        # 127.0.0.1 - see core.server.MANAGED_HOST) - drop it explicitly
        # rather than relying on the generic unknown-key filter below, so
        # it's clear this one's gone on purpose, not just unrecognized.
        on_disk.pop("server_host", None)
        # overwrite_existing (Batch's old Overwrite checkbox prefill) was
        # replaced by Batch's "Already captioned images" radio, which
        # always starts on "Only add what's missing" - no setting.
        on_disk.pop("overwrite_existing", None)
        # v0.9 replaced per-backend loading with the pipeline. A settings
        # file from before that has no pipeline_* keys yet: carry over what
        # its old switches meant (Hydra was in use; something loaded at
        # launch). Nothing is written until the next Save.
        if "pipeline_run" not in on_disk:
            on_disk["pipeline_run"] = ["llama"] + (["hydra"] if on_disk.get("hydra_enabled") else [])
            on_disk.setdefault("pipeline_start_at_launch", bool(
                on_disk.get("autostart_managed_llama") or on_disk.get("hydra_autoload_model")
            ))
        defaults.update({k: v for k, v in on_disk.items() if k in defaults})
    else:
        log.debug("No settings.json yet at %s - using built-in defaults", SETTINGS_PATH)
    return AppConfig(**defaults)


VARIANT_NAME_MAX = 40
_NOT_VARIANT_CHAR = re.compile(r"[^a-z0-9_-]")


def clean_variant_names(variants: dict) -> dict:
    """Variant names as they're saved: a name is part of its pieces' id
    ("llama-long"), so it's made valid instead of failing the pipeline
    start later - lowercase, every character other than a-z, 0-9, - and _
    becomes "_", at most VARIANT_NAME_MAX long, empty -> "variant", and a
    name already taken (after all that) gets "_2", "_3"... Rows that aren't
    dicts are left alone (the caller validates the shape)."""
    out: dict = {}
    for backend_id, rows in variants.items():
        if not isinstance(rows, list):
            out[backend_id] = rows
            continue
        seen: set[str] = set()
        cleaned = []
        for row in rows:
            if not isinstance(row, dict):
                cleaned.append(row)
                continue
            base = _NOT_VARIANT_CHAR.sub("_", str(row.get("name", "")).strip().lower())[:VARIANT_NAME_MAX] or "variant"
            name, n = base, 2
            while name in seen:
                suffix = f"_{n}"
                name = base[:VARIANT_NAME_MAX - len(suffix)] + suffix
                n += 1
            seen.add(name)
            cleaned.append({**row, "name": name})
        out[backend_id] = cleaned
    return out


def save(cfg: AppConfig) -> AppConfig:
    """Writes settings.json and returns the config as written - with the
    variant names cleaned (clean_variant_names); callers keep that one."""
    cfg = replace(cfg, pipeline_variants=clean_variant_names(cfg.pipeline_variants))
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(
        json.dumps(asdict(cfg), indent=2), encoding="utf-8"
    )
    log.debug("Saved settings to %s", SETTINGS_PATH)
    return cfg
