"""Pseudonymise authors before any data leaves this computer (task C).

The raw files in data/raw/ (never committed) keep the real user names. Everything that is
committed or exported for teammates gets instead:
  - author_hash: SHA-256 of (secret salt + author name), first 16 hex characters. The same
    person always gets the same hash, so "how many different people commented" and
    "comments per author" still work, but the name cannot be read back.
  - text_raw with other users' @handles replaced by "@user" (YouTube replies start with the
    handle of the person they answer).

Why a salt: without one, anyone could hash a list of known user names and match them. The salt
is a long random secret in .env (AUTHOR_SALT), never committed. It must never change, or
every hash changes.

This is pseudonymisation, not anonymisation: the text, the url and the date could still lead
back to a public comment. See "Ethics and data use" in docs/methodology.md.
"""
from __future__ import annotations

import hashlib
import os

from .config import ROOT
from .preprocessing.cleaning import USER_MENTION_RE

HASH_CHARS = 16          # 64 bits: no collisions expected for ~100k different authors
MIN_SALT_LENGTH = 16


def get_salt() -> str:
    """Read AUTHOR_SALT from the environment / .env. Stops with an error if it is missing, so
    names are never hashed without a salt. The salt itself is never printed."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:   # pragma: no cover
        pass
    salt = os.getenv("AUTHOR_SALT", "").strip()
    if len(salt) < MIN_SALT_LENGTH:
        raise RuntimeError(
            "AUTHOR_SALT is missing or too short in .env. Add it once with:\n"
            "  .venv\\Scripts\\python -c \"import secrets; open('.env','a')"
            ".write('\\nAUTHOR_SALT='+secrets.token_hex(32)+'\\n')\"")
    return salt


def hash_author(name: str | None, salt: str) -> str:
    """'' for no author (news without a byline), otherwise a 16-character hex string."""
    if not name or not str(name).strip():
        return ""
    data = f"{salt}|{str(name).strip()}".encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:HASH_CHARS]


def mask_handles(text: str | None) -> str:
    """'@John-99 I agree' -> '@user I agree'."""
    return USER_MENTION_RE.sub("@user", text) if isinstance(text, str) else (text or "")


def pseudonymise(records: list[dict], salt: str) -> list[dict]:
    """Copies of the records with `author` replaced by `author_hash` and @handles in
    text_raw masked. The input records are not changed."""
    out = []
    for rec in records:
        new = {k: v for k, v in rec.items() if k != "author"}
        new["author_hash"] = hash_author(rec.get("author"), salt)
        if "text_raw" in new:
            new["text_raw"] = mask_handles(new["text_raw"])
        out.append(new)
    return out
