"""Task C: authors are pseudonymised and @handles masked before data is shared."""
import pytest

from smm import privacy
from smm.preprocessing import clean_text
from smm.privacy import hash_author, mask_handles, pseudonymise

SALT = "test-salt-0123456789abcdef"


def test_hash_is_stable_salted_and_short():
    h = hash_author("Jane Doe", SALT)
    assert h == hash_author(" Jane Doe ", SALT)          # same person -> same hash
    assert h != hash_author("Jane Doe", SALT + "x")      # depends on the salt
    assert h != hash_author("John Doe", SALT)
    assert len(h) == 16 and int(h, 16) >= 0
    assert "Jane" not in h


def test_no_author_gives_empty_hash():
    assert hash_author("", SALT) == hash_author(None, SALT) == ""


def test_mask_handles():
    assert mask_handles("@John-99 I agree with @mary.k.") == "@user I agree with @user."
    assert mask_handles("@@double and word@glued") == "@user and word@user"
    assert mask_handles(None) == ""


def test_cleaning_removes_every_handle_shape():
    assert clean_text("@Crochet-h1 my trick") == "my trick"
    assert clean_text("@C@Celestia4life she said") == "she said"
    assert clean_text("thanks @john.") == "thanks ."


def test_pseudonymise_removes_author_and_keeps_input_unchanged():
    recs = [{"id": "1", "author": "Jane Doe", "text_raw": "@Bob thanks", "text_clean": "thanks"},
            {"id": "2", "author": "", "text_raw": "Emirates news"}]
    out = pseudonymise(recs, SALT)
    assert all("author" not in r for r in out)
    assert out[0]["author_hash"] == hash_author("Jane Doe", SALT) and out[1]["author_hash"] == ""
    assert out[0]["text_raw"] == "@user thanks"
    assert recs[0]["author"] == "Jane Doe"               # original records untouched
    assert "Jane" not in str(out) and "Bob" not in str(out)


def test_missing_or_short_salt_stops(monkeypatch):
    monkeypatch.setattr(privacy, "ROOT", privacy.ROOT / "does-not-exist")   # no .env is read
    monkeypatch.delenv("AUTHOR_SALT", raising=False)
    with pytest.raises(RuntimeError, match="AUTHOR_SALT"):
        privacy.get_salt()
    monkeypatch.setenv("AUTHOR_SALT", "short")
    with pytest.raises(RuntimeError):
        privacy.get_salt()
    monkeypatch.setenv("AUTHOR_SALT", SALT)
    assert privacy.get_salt() == SALT
