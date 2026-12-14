"""The API key, stored only as a salted hash (cfg.api_key_hash) - never
the key itself, so settings.json, a backup of it or the log don't give it
away. The key is shown once, when it's generated or typed in Settings ->
API; scripts keep their own copy.

PBKDF2-HMAC-SHA256 with a random salt and HASH_ITERATIONS rounds - slow on
purpose (about 0.1s), so a hash can't be turned back into a typed-in key
by trying millions of guesses. Generated keys (generate()) are long and
random anyway. A key that matched once is remembered for this run
(KeyChecker), so only the first call - and every wrong key - pays the
0.1s; the API's rate limit caps how many wrong ones can be tried.

Format: "pbkdf2_sha256$<iterations>$<salt hex>$<hash hex>". "" = no key.
Plain data, no Gradio.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading

HASH_ITERATIONS = 200_000
PREFIX = "pbkdf2_sha256"
GENERATED_PREFIX = "xt_"


def generate() -> str:
    """A new random key: "xt_" + 43 URL-safe characters (256 bits)."""
    return GENERATED_PREFIX + secrets.token_urlsafe(32)


def hash_key(key: str, iterations: int = HASH_ITERATIONS) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", key.encode("utf-8"), salt, iterations)
    return f"{PREFIX}${iterations}${salt.hex()}${digest.hex()}"


def verify(key: str, stored: str) -> bool:
    """Whether `key` is the one `stored` was made from. False for a
    malformed or empty stored hash."""
    try:
        prefix, iterations, salt, digest = stored.split("$")
        if prefix != PREFIX:
            return False
        got = hashlib.pbkdf2_hmac("sha256", key.encode("utf-8"), bytes.fromhex(salt), int(iterations))
        return hmac.compare_digest(got, bytes.fromhex(digest))
    except (ValueError, TypeError):
        return False


def is_valid_hash(stored: str) -> bool:
    parts = stored.split("$")
    return len(parts) == 4 and parts[0] == PREFIX and parts[1].isdigit()


class KeyChecker:
    """verify() with memory: the last key that matched a stored hash is
    kept (as its SHA-256, not in clear) until the stored hash changes."""

    def __init__(self):
        self._lock = threading.Lock()
        self._for = ""  # the stored hash the remembered key matched
        self._ok = b""  # SHA-256 of that key

    def check(self, key: str, stored: str) -> bool:
        quick = hashlib.sha256(key.encode("utf-8")).digest()
        with self._lock:
            if stored and stored == self._for and hmac.compare_digest(quick, self._ok):
                return True
        if not verify(key, stored):
            return False
        with self._lock:
            self._for, self._ok = stored, quick
        return True
