"""API keys must never reach logs/ (smm/redact.py, used by collect.py)."""
import io
import logging

from smm.redact import MASK, RedactFilter, install, redact

FAKE_GOOGLE = "AIza" + "x" * 35          # same shape as a YouTube Data API key, not a real one
FAKE_NEWS = "0123456789abcdef0123456789abcdef"

# The real message requests gave on 11 Dec, with a fake key.
SSL_ERROR = ("HTTPSConnectionPool(host='www.googleapis.com', port=443): Max retries exceeded with url: "
             f"/youtube/v3/search?part=snippet&q=Emirates+airline&type=video&key={FAKE_GOOGLE}"
             "&publishedAfter=2025-01-01T00%3A00%3A00Z (Caused by SSLError(...))")


def test_url_key_parameters_are_hidden():
    out = redact(SSL_ERROR)
    assert FAKE_GOOGLE not in out
    assert f"key={MASK}&publishedAfter" in out          # the rest of the URL stays readable
    assert "q=Emirates+airline" in out
    news = f"401 Client Error for url: https://newsapi.org/v2/everything?q=Etihad&apiKey={FAKE_NEWS}"
    assert redact(news).endswith(f"apiKey={MASK}")
    assert redact("x?api_key=abc123&y=1") == f"x?api_key={MASK}&y=1"


def test_google_key_and_known_secrets_hidden_anywhere():
    assert FAKE_GOOGLE not in redact(f"bad key {FAKE_GOOGLE} given")
    assert redact(f"header X-Api-Key: {FAKE_NEWS}", secrets=[FAKE_NEWS]) == f"header X-Api-Key: {MASK}"
    # Empty and very short values (unset keys) must not blank out ordinary text.
    assert redact("Emirates / youtube failed", secrets=["", "a"]) == "Emirates / youtube failed"


def test_text_without_keys_is_unchanged():
    for s in ["Emirates / youtube: saved 8675 mentions", "pageToken=CAoQAA", "monkey=1", "?keyword=Emirates"]:
        assert redact(s) == s


def _capture(secrets=()):
    stream = io.StringIO()
    root = logging.getLogger("test_redact_root")
    root.handlers, root.propagate, root.level = [], False, logging.INFO
    root.addHandler(logging.StreamHandler(stream))
    install(secrets, logger=root)
    return root, stream


def test_log_filter_redacts_args_child_loggers_and_tracebacks():
    root, stream = _capture(secrets=[FAKE_NEWS])
    root.error("%s failed: %s", "Emirates / youtube", Exception(SSL_ERROR))
    child = root.getChild("collectors.news")            # like smm.collectors.news under the root
    child.warning("NewsAPI said %s", FAKE_NEWS)
    try:
        raise RuntimeError(f"GET https://x/?key={FAKE_GOOGLE}")
    except RuntimeError:
        root.exception("crash")
    out = stream.getvalue()
    assert FAKE_GOOGLE not in out and FAKE_NEWS not in out
    assert "Emirates / youtube failed" in out and "Traceback" in out and out.count(MASK) >= 3


def test_filter_keeps_every_record():
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, "saved %d", (5,), None)
    assert RedactFilter().filter(rec) and rec.getMessage() == "saved 5"
