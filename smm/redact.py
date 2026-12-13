"""Hide API keys and other secrets in log and error messages.

requests puts the whole URL in its error messages, and the YouTube and NewsAPI keys are URL
parameters (`key=...`, `apiKey=...`), so an SSL or HTTP error would write the key into
logs/. Every message that collect.py logs or prints goes through `redact` first:
  - the value of any key-like URL parameter (key, apiKey, api_key, access_token,
    client_secret) becomes REDACTED;
  - Google API keys (AIza...) are hidden wherever they appear;
  - the exact values of the secrets in .env are hidden wherever they appear.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterable

MASK = "REDACTED"
_URL_PARAM = re.compile(r"(?i)([?&;](?:key|api_?key|access_token|client_secret)=)[^&\s'\"<>)]+")
_GOOGLE_KEY = re.compile(r"AIza[0-9A-Za-z_\-]{30,}")


def redact(text: object, secrets: Iterable[str] = ()) -> str:
    """`text` as a string, with key parameters, Google keys and the given secrets hidden."""
    s = str(text)
    # Longest first, so a secret that contains another one is hidden whole.
    for secret in sorted({x for x in secrets if x and len(x) >= 6}, key=len, reverse=True):
        s = s.replace(secret, MASK)
    s = _URL_PARAM.sub(lambda m: m.group(1) + MASK, s)
    return _GOOGLE_KEY.sub(MASK, s)


class RedactFilter(logging.Filter):
    """Logging filter that redacts the formatted message, traceback and stack of each record."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self.secrets = tuple(secrets)

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage(), self.secrets)
        record.args = None
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text, self.secrets)
        if record.stack_info:
            record.stack_info = redact(record.stack_info, self.secrets)
        return True


def install(secrets: Iterable[str] = (), logger: logging.Logger | None = None) -> RedactFilter:
    """Add a RedactFilter to every handler of `logger` (default: the root logger).

    A filter on the handler (not the logger) also sees records from child loggers such as
    smm.collectors.youtube.
    """
    f = RedactFilter(secrets)
    for h in (logger or logging.getLogger()).handlers:
        h.addFilter(f)
    return f
