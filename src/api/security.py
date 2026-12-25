from __future__ import annotations

import hashlib
import hmac
import os


def hash_pii(value: str) -> str:
    """Deterministically hash PII using HMAC-SHA256 and a configurable salt."""
    salt = os.getenv("SENTINEL_PII_SALT", "dev-pii-salt")
    return hmac.new(
        salt.encode("utf-8"),
        str(value).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
