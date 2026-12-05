"""Installs llama-server.exe (+ matching CUDA runtime, where applicable)
from ggml-org/llama.cpp's GitHub releases - the in-app replacement for
what used to be a hand-run, CUDA-13.3-only setup-tagger.cmd.

llama.cpp ships nightly-numbered builds ("b10656", "b10700", ...) with
no stable "latest" pointer asset, so plan_install() asks GitHub live for
the newest releases (newest-first by creation date) and takes the first
that actually has the chosen backend's zip(s). That skips releases
without binaries (semver ones like "v1.1.1" carry only a text file) and a
build whose Windows assets are still uploading.

Backends are picked by family, not exact version: upstream bumps the
CUDA/ROCm version in the asset names now and then (cuda-13.3 became
cuda-13.5, rocm-7.14 became rocm-10.0), so each BackendDef's stub_regex
matches any version of its family and the highest one in the release
wins. The cudart zip must carry the same stub as the main zip.

Reuses core.downloads' DownloadItem/download_one for the actual byte
transfer - a llama.cpp release zip is just as much a (url, dest_path,
label, size_bytes) as a curated model file, so there's no reason to
duplicate that streaming/progress logic here.

Every backend's install lands in the same canonical INSTALL_DIR
(server.py's LLAMA_SERVER_EXE always points there) - switching backends
means wiping and reinstalling, not keeping several side by side. That
mirrors this app's general preference for one obvious piece of state
over configurable multiplicity, and avoids several-GB of stale unused
backends silently accumulating on disk. MARKER_FILENAME is written only
after a fully successful install, specifically so a failed/aborted
attempt never leaves the UI claiming a backend is installed when it
might not actually work.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import requests

from core.config import ROOT_DIR
from core.downloads import DownloadItem, download_one

log = logging.getLogger(__name__)

GITHUB_API = "https://api.github.com/repos/ggml-org/llama.cpp"
REQUEST_TIMEOUT = 15

INSTALL_DIR = ROOT_DIR / "llama"
MARKER_FILENAME = ".llama_backend.json"


class InstallError(RuntimeError):
    pass


@dataclass
class BackendDef:
    label: str
    # Matches <stub> in "llama-<tag>-bin-win-<stub>-x64.zip"; of several
    # matches the highest version (the numbers in the stub) wins.
    stub_regex: str
    # Also needs "cudart-llama-bin-win-<same stub>-x64.zip".
    cudart: bool = False


# Dict order is display order; callers use this directly for a dropdown's
# choices. "cuda-13" is the default selection shown in the UI/CLI - not
# an auto-detected guess, just the newest/most broadly applicable choice.
BACKENDS: dict[str, BackendDef] = {
    "cuda-13": BackendDef("CUDA 13 (newest, most Nvidia GPUs)", r"cuda-13(?:\.\d+)*", cudart=True),
    "cuda-12": BackendDef("CUDA 12 (older Nvidia GPUs/drivers)", r"cuda-12(?:\.\d+)*", cudart=True),
    "rocm": BackendDef("ROCm (AMD GPUs)", r"rocm-\d+(?:\.\d+)*"),
    "cpu": BackendDef("CPU only (no GPU)", r"cpu"),
}

DEFAULT_BACKEND = "cuda-13"

# Ids written into install markers before backends were picked by family.
_LEGACY_IDS = {"cuda-13.3": "cuda-13", "cuda-12.4": "cuda-12", "rocm-7.14": "rocm"}

# How many of the newest releases plan_install() looks through (GitHub's
# per_page maximum). Deep on purpose: if upstream drops a family (say CUDA
# 13 once 14 is out), its option keeps installing the last build that had
# it for months instead of failing right away.
RELEASES_TO_CHECK = 100


@dataclass
class InstallAsset:
    url: str
    filename: str
    size_bytes: int


@dataclass
class InstallPlan:
    backend_id: str
    build_tag: str
    main_asset: InstallAsset
    cudart_asset: Optional[InstallAsset]

    @property
    def total_bytes(self) -> int:
        total = self.main_asset.size_bytes
        if self.cudart_asset:
            total += self.cudart_asset.size_bytes
        return total


def _asset(raw: dict) -> InstallAsset:
    return InstallAsset(url=raw["browser_download_url"], filename=raw["name"], size_bytes=raw["size"])


def _plan_from_release(backend_id: str, release: dict) -> Optional[InstallPlan]:
    """The plan for this release, or None if it lacks the backend's zip(s)."""
    backend = BACKENDS[backend_id]
    tag = release.get("tag_name", "")
    assets_by_name = {a["name"]: a for a in release.get("assets", [])}
    main_re = re.compile(
        rf"llama-{re.escape(tag)}-bin-win-(?P<stub>{backend.stub_regex})-x64\.zip"
    )
    candidates = []
    for name, raw in assets_by_name.items():
        m = main_re.fullmatch(name)
        if m is None:
            continue
        stub = m.group("stub")
        cudart_raw = assets_by_name.get(f"cudart-llama-bin-win-{stub}-x64.zip")
        if backend.cudart and cudart_raw is None:
            continue
        version = tuple(int(n) for n in re.findall(r"\d+", stub))
        candidates.append((version, raw, cudart_raw if backend.cudart else None))
    if not candidates:
        return None
    _, main_raw, cudart_raw = max(candidates, key=lambda c: c[0])
    return InstallPlan(
        backend_id=backend_id, build_tag=tag, main_asset=_asset(main_raw),
        cudart_asset=_asset(cudart_raw) if cudart_raw else None,
    )


def plan_install(backend_id: str) -> InstallPlan:
    if backend_id not in BACKENDS:
        raise InstallError(f"Unknown backend: {backend_id}")

    resp = requests.get(
        f"{GITHUB_API}/releases", params={"per_page": RELEASES_TO_CHECK}, timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    releases = resp.json()
    if not releases:
        raise InstallError("GitHub returned no llama.cpp releases.")
    for release in releases:
        if release.get("draft"):
            continue
        plan = _plan_from_release(backend_id, release)
        if plan is not None:
            log.info("llama.cpp build %s: %s", plan.build_tag, plan.main_asset.filename)
            return plan
    raise InstallError(
        f"None of the newest {len(releases)} llama.cpp releases has a Windows "
        f"{BACKENDS[backend_id].label} build - the release layout may have changed upstream."
    )


def install(
    plan: InstallPlan,
    should_abort: Callable[[], bool],
    on_progress: Optional[Callable[[int], None]] = None,
    on_phase: Optional[Callable[[str], None]] = None,
) -> bool:
    """Downloads + extracts `plan` into INSTALL_DIR, wiping any previous
    install first. Returns True on a completed install, False if
    should_abort() cut it short (mirrors download_one's own convention).
    on_progress is called with cumulative bytes written across both the
    main and cudart downloads (not per-file) - simplest thing that gives
    a single sensible progress bar. on_phase, if given, is called with a
    short phase name ("downloading", "extracting") for status text."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="xenotagger-llama-install-"))

    assets = [plan.main_asset] + ([plan.cudart_asset] if plan.cudart_asset else [])
    downloaded_paths: list[Path] = []
    bytes_before_current = 0

    try:
        if on_phase:
            on_phase("downloading")
        for asset in assets:
            dest = tmp_dir / asset.filename

            def combined_progress(written: int, _base=bytes_before_current) -> None:
                if on_progress:
                    on_progress(_base + written)

            item = DownloadItem(url=asset.url, dest_path=dest, label=asset.filename, size_bytes=asset.size_bytes)
            completed = download_one(item, should_abort, combined_progress)
            if not completed:
                log.info("llama.cpp install aborted during download of %s", asset.filename)
                return False
            downloaded_paths.append(dest)
            bytes_before_current += asset.size_bytes

        if should_abort():
            log.info("llama.cpp install aborted before extraction")
            return False

        if on_phase:
            on_phase("extracting")
        if INSTALL_DIR.exists():
            shutil.rmtree(INSTALL_DIR)
        INSTALL_DIR.mkdir(parents=True)
        for zip_path in downloaded_paths:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(INSTALL_DIR)

        marker = {"backend_id": plan.backend_id, "label": BACKENDS[plan.backend_id].label, "build_tag": plan.build_tag}
        (INSTALL_DIR / MARKER_FILENAME).write_text(json.dumps(marker, indent=2), encoding="utf-8")
        log.info("llama.cpp installed: %s (%s) into %s", plan.backend_id, plan.build_tag, INSTALL_DIR)
        return True
    finally:
        for path in downloaded_paths:
            path.unlink(missing_ok=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def installed_info() -> Optional[dict]:
    marker_path = INSTALL_DIR / MARKER_FILENAME
    if not marker_path.exists():
        return None
    try:
        info = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("Could not read %s: %s", marker_path, exc)
        return None
    if info.get("backend_id") in _LEGACY_IDS:
        info["backend_id"] = _LEGACY_IDS[info["backend_id"]]
    return info
