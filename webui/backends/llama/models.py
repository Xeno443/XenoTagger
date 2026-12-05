"""Discover and sanity-check GGUF vision models under webui/models/.

Real-world GGUF repos put everything in one flat folder: several quant
variants of the main model, sometimes more than one mmproj precision, and
occasionally unrelated sidecar files (e.g. speculative-decoding "draft"
models). So instead of requiring exactly one model file and one mmproj
file per folder, each main-model quant becomes its own selectable
ModelVariant, each mmproj file becomes its own selectable MmprojVariant,
and callers explicitly pair one of each (see resolve_selection below).

Classification is filename-only and cheap: any GGUF file whose name
contains "mmproj" (case-insensitive) is a projector, anything matching
IGNORED_SUBSTRINGS is a sidecar to skip, everything else is treated as a
main model. The expensive part - actually opening a file and parsing its
GGUF header for architecture/validity - is cached in CACHE_PATH, keyed by
path/size/mtime, so a folder of multi-gigabyte quants doesn't get
re-read on every scan_all() call (e.g. every Models-tab Refresh); only
files that are new or have changed on disk since the last scan pay that
cost again.

Separately, load_curated_models()/merge_curated() fold in
config/models_source.json - a checked-in (not gitignored, unlike
CACHE_PATH/settings.json) list of downloadable model families the Models
tab can advertise even before anything's been downloaded. Merging happens
at the individual quant/mmproj level within one ModelGroup per family, not
by hiding a whole row once any one file of that family exists locally -
otherwise downloading a single quant would make the rest of that family's
curated quants disappear from the UI.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from core.config import MODELS_DIR, WEBUI_DIR, AppConfig

log = logging.getLogger(__name__)

CACHE_PATH = WEBUI_DIR / "config" / "models_cache.json"
MODELS_SOURCE_PATH = WEBUI_DIR / "config" / "models_source.json"

GGUF_MAGIC = b"GGUF"

# Filenames containing any of these are neither the main model nor an
# mmproj - e.g. speculative-decoding draft-model sidecars. Extend as new
# kinds of auxiliary GGUF files show up in the wild.
IGNORED_SUBSTRINGS = ("draft", "dflash", "speculative")


@dataclass
class ModelVariant:
    name: str  # "<folder>/<file stem>", shown in the UI
    folder: Path
    model_path: Path
    architecture: Optional[str] = None
    valid: bool = False
    error: Optional[str] = None


@dataclass
class MmprojVariant:
    name: str  # "<folder>/<file stem>"
    folder: Path
    mmproj_path: Path
    valid: bool = False
    error: Optional[str] = None


def _read_gguf_metadata(path: Path) -> tuple[bool, Optional[str], Optional[str]]:
    """Returns (is_valid_gguf, architecture, error). Slow - reads/parses the
    GGUF header, which for a multi-GB file is the expensive part of a scan.
    Callers should go through _cached_metadata instead of calling directly.
    """
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
    except OSError as exc:
        return False, None, f"could not read file: {exc}"
    if magic != GGUF_MAGIC:
        return False, None, "not a valid GGUF file (bad magic bytes)"

    try:
        import gguf  # optional dependency, gives us architecture/quant info

        reader = gguf.GGUFReader(str(path))
        arch_field = reader.fields.get("general.architecture")
        arch = None
        if arch_field is not None and arch_field.parts:
            arch = bytes(arch_field.parts[-1]).decode("utf-8", "ignore")
        return True, arch, None
    except ImportError:
        return True, None, None
    except Exception as exc:  # noqa: BLE001 - metadata is best-effort
        return True, None, f"gguf header parse warning: {exc}"


# Held around every load-modify-save of CACHE_PATH - a scan (Models tab
# refresh) and a download's cache_file_metadata() can run at the same time
# on different threads, and the later save would drop the other's entries.
_cache_lock = threading.Lock()


def _load_cache() -> dict:
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def _cached_metadata(path: Path, cache: dict) -> tuple[bool, Optional[str], Optional[str]]:
    """Like _read_gguf_metadata, but skips the parse if `path` is unchanged
    (same size + mtime) since it was last cached.
    """
    key = str(path)
    stat = path.stat()

    entry = cache.get(key)
    if entry is not None and entry.get("mtime") == stat.st_mtime and entry.get("size") == stat.st_size:
        # Cache hits are the routine/fast path on every scan - not logged,
        # or this would flood the buffer since scans happen often.
        return entry["valid"], entry.get("architecture"), entry.get("error")

    log.debug("New or changed GGUF, parsing header: %s", path)
    valid, arch, err = _read_gguf_metadata(path)
    if not valid:
        log.debug("%s is not a valid GGUF: %s", path, err)
    cache[key] = {
        "mtime": stat.st_mtime,
        "size": stat.st_size,
        "valid": valid,
        "architecture": arch,
        "error": err,
    }
    return valid, arch, err


def cache_file_metadata(path: Path) -> None:
    """Parses one GGUF's header into the cache now (if new or changed), so
    the next scan_all() doesn't have to. Run right after a model download
    finishes (DownloadItem.after_download), on the download thread - the
    multi-second parse of a new multi-GB file then happens before the
    "Downloaded" popup instead of in the Models tab's refresh after it."""
    with _cache_lock:
        cache = _load_cache()
        _cached_metadata(path, cache)
        _save_cache(cache)


def _scan_all() -> tuple[list[ModelVariant], list[MmprojVariant]]:
    with _cache_lock:
        return _scan_all_locked()


def _scan_all_locked() -> tuple[list[ModelVariant], list[MmprojVariant]]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cache = _load_cache()
    seen_keys: set[str] = set()
    models: list[ModelVariant] = []
    mmprojs: list[MmprojVariant] = []

    for folder in sorted(p for p in MODELS_DIR.iterdir() if p.is_dir()):
        for path in sorted(folder.glob("*.gguf")):
            lower = path.name.lower()
            if any(s in lower for s in IGNORED_SUBSTRINGS):
                continue

            seen_keys.add(str(path))
            display_name = f"{folder.name}/{path.stem}"

            if "mmproj" in lower:
                ok, _, err = _cached_metadata(path, cache)
                mmprojs.append(
                    MmprojVariant(
                        name=display_name, folder=folder, mmproj_path=path,
                        valid=ok, error=err,
                    )
                )
            else:
                ok, arch, err = _cached_metadata(path, cache)
                models.append(
                    ModelVariant(
                        name=display_name, folder=folder, model_path=path,
                        architecture=arch, valid=ok, error=err,
                    )
                )

    # Drop cache entries for files that no longer exist, so it doesn't grow
    # forever as models get swapped out.
    stale_keys = set(cache) - seen_keys
    if stale_keys:
        log.debug("Pruning %d stale cache entries (file no longer present)", len(stale_keys))
        for key in stale_keys:
            del cache[key]
    _save_cache(cache)

    _log_changed(
        "scan", logging.DEBUG, "Scanned %s: %d model(s), %d mmproj(s) (%d invalid)",
        MODELS_DIR, len(models), len(mmprojs),
        sum(1 for m in models if not m.valid) + sum(1 for m in mmprojs if not m.valid),
    )
    return models, mmprojs


# Scans and resolve_selection() run every few seconds (the pipeline
# status refresh asks setup_problem()) - their outcome is logged only when
# it differs from the last one on the same channel.
_last_logged: dict[str, str] = {}


def _log_changed(channel: str, level: int, msg: str, *args) -> None:
    text = msg % args
    if _last_logged.get(channel) != text:
        _last_logged[channel] = text
        log.log(level, "%s", text)


def scan_all() -> tuple[list[ModelVariant], list[MmprojVariant]]:
    """One scan pass returning both lists - use this over the two functions
    below when you need both, to avoid walking webui/models/ twice."""
    return _scan_all()


def scan_model_variants() -> list[ModelVariant]:
    models, _ = _scan_all()
    return models


def scan_mmproj_variants() -> list[MmprojVariant]:
    _, mmprojs = _scan_all()
    return mmprojs


def mmprojs_for_folder(folder: Path) -> list[MmprojVariant]:
    return [m for m in scan_mmproj_variants() if m.folder == folder]


@dataclass
class ModelGroup:
    folder: Path
    name: str  # folder.name - what the Models tab table shows as the row label
    quants: list[ModelVariant]  # sorted; empty if the folder somehow has no usable model file
    mmprojs: list[MmprojVariant]  # sorted; empty means this group can't actually be selected
    curated: Optional["CuratedModel"] = None  # set by merge_curated() below, if a curated entry matches


def group_models(models: list[ModelVariant], mmprojs: list[MmprojVariant]) -> list[ModelGroup]:
    """Regroups scan_all()'s flat per-file lists into one entry per model
    DIRECTORY, for the Models tab's grouped display - a directory's several
    quants and mmproj precisions become dropdown choices on that one row,
    not separate top-level rows each. A folder with quants but no usable
    mmproj still gets a group rather than being silently dropped, so the
    Models tab can show it exists and explain why it can't be selected."""
    folders = sorted(
        {m.folder for m in models} | {m.folder for m in mmprojs},
        key=lambda f: f.name.lower(),
    )
    return [
        ModelGroup(
            folder=folder,
            name=folder.name,
            quants=sorted((m for m in models if m.folder == folder), key=lambda m: m.name),
            mmprojs=sorted((m for m in mmprojs if m.folder == folder), key=lambda m: m.name),
        )
        for folder in folders
    ]


@dataclass
class CuratedQuant:
    name: str  # bare file stem, e.g. "gemma-4-12b-it-Q4_K_M" - no folder prefix
    url: str
    size_bytes: int


@dataclass
class CuratedMmproj:
    name: str
    url: str
    size_bytes: int


@dataclass
class CuratedModel:
    folder_name: str  # matched against a local ModelGroup's folder.name
    name: str  # human-readable, for display only
    description: str
    source_org: str
    source_url: str
    quants: list[CuratedQuant]
    mmprojs: list[CuratedMmproj]


def load_curated_models() -> list[CuratedModel]:
    """Reads config/models_source.json - checked into git (unlike this
    module's other two config/*.json files), since it's a shared curated
    list rather than per-install state. Missing or malformed data degrades
    to "no curated entries" rather than breaking the Models tab, since this
    is optional decoration over the real local scan, not load-bearing."""
    try:
        raw = json.loads(MODELS_SOURCE_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("Could not read %s: %s", MODELS_SOURCE_PATH, exc)
        return []

    curated: list[CuratedModel] = []
    for entry in raw.get("models", []):
        try:
            curated.append(
                CuratedModel(
                    folder_name=entry["folder_name"],
                    name=entry["name"],
                    description=entry.get("description", ""),
                    source_org=entry.get("source_org", ""),
                    source_url=entry.get("source_url", ""),
                    quants=[CuratedQuant(**q) for q in entry.get("quants", [])],
                    mmprojs=[CuratedMmproj(**m) for m in entry.get("mmprojs", [])],
                )
            )
        except (KeyError, TypeError) as exc:
            log.warning("Skipping malformed entry in %s: %s", MODELS_SOURCE_PATH, exc)
    return curated


def merge_curated(groups: list[ModelGroup], curated: list[CuratedModel]) -> list[ModelGroup]:
    """Folds curated entries into `groups` by matching folder_name against
    ModelGroup.folder.name, in place on whichever group already exists -
    this is what keeps a curated family's remaining quants visible after
    just one of them gets downloaded (see this module's own docstring). A
    curated entry with no local folder yet gets a brand-new all-curated
    group appended (empty quants/mmprojs, so nothing about it is
    selectable until something's actually downloaded)."""
    by_folder = {g.folder.name: g for g in groups}
    result = list(groups)
    for c in curated:
        existing = by_folder.get(c.folder_name)
        if existing is not None:
            existing.curated = c
        else:
            new_group = ModelGroup(
                folder=MODELS_DIR / c.folder_name, name=c.folder_name,
                quants=[], mmprojs=[], curated=c,
            )
            result.append(new_group)
            by_folder[c.folder_name] = new_group
    return sorted(result, key=lambda g: g.name.lower())


def resolve_selection(cfg: AppConfig) -> tuple[Optional[Path], Optional[Path], Optional[str]]:
    """Returns (model_path, mmproj_path, error) for the configured selection.

    An empty cfg.mmproj_name means "auto-pick the largest mmproj in the
    model's own folder" (largest = usually the highest-precision projector).
    """
    def outcome(level: int, msg: str, *args) -> None:
        _log_changed("selection", level, "resolve_selection: " + msg, *args)

    if not cfg.model_name:
        outcome(logging.DEBUG, "no model configured")
        return None, None, "No model selected."

    model = next((m for m in scan_model_variants() if m.name == cfg.model_name), None)
    if model is None:
        outcome(logging.WARNING, "configured model '%s' not found by scan", cfg.model_name)
        return None, None, f"Selected model '{cfg.model_name}' no longer exists."
    if not model.valid:
        outcome(logging.WARNING, "model '%s' is invalid: %s", cfg.model_name, model.error)
        return None, None, f"Selected model '{cfg.model_name}' is invalid: {model.error}"

    candidates = mmprojs_for_folder(model.folder)
    if not candidates:
        outcome(logging.WARNING, "no mmproj found in %s", model.folder)
        return None, None, f"No mmproj GGUF found in {model.folder}."

    auto = ""
    if cfg.mmproj_name:
        mmproj = next((m for m in candidates if m.name == cfg.mmproj_name), None)
        if mmproj is None:
            outcome(logging.WARNING, "configured mmproj '%s' not found by scan", cfg.mmproj_name)
            return None, None, f"Selected mmproj '{cfg.mmproj_name}' no longer exists."
    else:
        mmproj = max(candidates, key=lambda m: m.mmproj_path.stat().st_size)
        auto = " (auto-picked, the largest)"

    if not mmproj.valid:
        outcome(logging.WARNING, "mmproj '%s' is invalid: %s", mmproj.name, mmproj.error)
        return None, None, f"Selected mmproj '{mmproj.name}' is invalid: {mmproj.error}"

    outcome(logging.DEBUG, "model=%s mmproj=%s%s", model.model_path, mmproj.mmproj_path, auto)
    return model.model_path, mmproj.mmproj_path, None
