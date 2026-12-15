"""HTTPS for the app (Settings -> API, cfg.api_https): a self-signed
certificate - private use, no certificate authority. Made by openssl.exe
(the portable Git ships one; else whatever is on PATH) into
webui/config/ next to settings.json, gitignored. Gradio's launch loads it
(app.main) - only at app start, so a new certificate needs Restart app.

check() is the pre-launch test app.main runs: the two files exist and
belong together (loaded the way the web server will load them). Clients
can't check a self-signed certificate against anything, so they either
skip the check or compare fingerprint() - shown on Settings -> API.

Plain files and a subprocess, no Gradio.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import socket
import ssl
import subprocess
from pathlib import Path
from typing import Optional

from .config import ROOT_DIR, SETTINGS_PATH

log = logging.getLogger(__name__)

CERT_NAME = "xtapi-cert.pem"
KEY_NAME = "xtapi-key.pem"
VALID_DAYS = 3650


def cert_path() -> Path:
    # Next to settings.json - a scratch instance (SETTINGS_PATH moved) gets its own.
    return SETTINGS_PATH.parent / CERT_NAME


def key_path() -> Path:
    return SETTINGS_PATH.parent / KEY_NAME


def find_openssl() -> Optional[str]:
    """The portable Git's native openssl.exe (mingw64 - the MSYS one in
    usr/bin rewrites "/CN=..." into a Windows path), else PATH."""
    for candidate in (ROOT_DIR / "system" / "git" / "mingw64" / "bin" / "openssl.exe",
                      ROOT_DIR / "system" / "git" / "usr" / "bin" / "openssl.exe"):
        if candidate.is_file():
            return str(candidate)
    return shutil.which("openssl")


def local_names() -> tuple[list[str], list[str]]:
    """(host names, IP addresses) this PC answers to - the certificate's
    names, and what the API's host check accepts while listening."""
    names = ["localhost"]
    ips = ["127.0.0.1"]
    try:
        host = socket.gethostname()
        names.append(host)
        for ip in socket.gethostbyname_ex(host)[2]:
            if ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return names, ips


def make_certificate() -> tuple[bool, str]:
    """A new self-signed certificate + key (replacing old ones) for this
    PC's names and addresses. (ok, message)."""
    openssl = find_openssl()
    if openssl is None:
        return False, "openssl.exe wasn't found (it comes with the portable install's Git)."
    names, ips = local_names()
    san = ",".join([f"DNS:{n}" for n in names] + [f"IP:{ip}" for ip in ips])
    cert, key = cert_path(), key_path()
    cert.parent.mkdir(parents=True, exist_ok=True)
    cmd = [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256",
           "-days", str(VALID_DAYS), "-keyout", str(key), "-out", str(cert),
           "-subj", "/CN=XenoTagger", "-addext", f"subjectAltName={san}"]
    env = dict(os.environ, MSYS_NO_PATHCONV="1")  # in case the MSYS openssl is used
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=env,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"openssl failed: {exc}"
    if done.returncode != 0 or (problem := check()):
        detail = (done.stderr or "").strip().splitlines()[-1:] or [problem or "unknown error"]
        log.warning("Making the HTTPS certificate failed: %s", done.stderr.strip() or problem)
        return False, f"Making the certificate failed: {detail[0]}"
    log.info("Made a self-signed HTTPS certificate for %s (fingerprint %s)", san, fingerprint())
    return True, "Certificate made. Restart app to use it."


def check() -> Optional[str]:
    """None when the certificate and key are there and belong together,
    else why not - loaded the way the web server will load them."""
    cert, key = cert_path(), key_path()
    if not cert.is_file() or not key.is_file():
        return "there's no certificate yet - click \"Make certificate\" on Settings -> API"
    try:
        ssl.create_default_context(ssl.Purpose.CLIENT_AUTH).load_cert_chain(str(cert), str(key))
    except (ssl.SSLError, OSError, ValueError) as exc:
        return f"the certificate can't be used ({exc})"
    return None


def fingerprint() -> str:
    """SHA-256 fingerprint "AB:CD:..." of the certificate, "" if none."""
    try:
        der = ssl.PEM_cert_to_DER_cert(cert_path().read_text(encoding="ascii"))
    except (OSError, ValueError):
        return ""
    digest = hashlib.sha256(der).hexdigest().upper()
    return ":".join(digest[i:i + 2] for i in range(0, len(digest), 2))
