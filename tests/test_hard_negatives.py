"""ignore_phrases in the relevance rules, and the hard-negative helpers."""
from smm.hard_negatives import dedupe, needs_reading, to_rows
from smm.preprocessing.pipeline import is_relevant, remove_phrases
from smm.schema import Mention

RULES = {"must_contain_any": ["emirates"], "exclude_if_contains": ["emirates stadium"],
         "ignore_phrases": ["united arab emirates", "mall of the emirates"]}


def test_ignore_phrases_do_not_count_but_real_mentions_do():
    rel = lambda t: is_relevant(t, RULES["must_contain_any"], RULES["exclude_if_contains"], RULES["ignore_phrases"])  # noqa: E731
    assert not rel("visit the united arab emirates this winter")
    assert rel("emirates flights to the united arab emirates")          # still names the airline
    assert not rel("new shops at mall of the emirates")
    assert not rel("arsenal won at emirates stadium")                   # exclusion as before
    assert remove_phrases("the united arab emirates", ["united arab emirates"]).strip() == "the"


def test_without_ignore_phrases_behaviour_is_unchanged():
    assert is_relevant("visit the united arab emirates", ["emirates"], [])


def m(id_, text, kind="article", source="news_rss", title=""):
    return Mention(id=id_, source=source, kind=kind, brand="Emirates", keyword="q", text=text,
                   title=title or text, created_at="2026-12-01T00:00:00+00:00")


def test_to_rows_keeps_only_texts_with_the_brand_word_and_flags_rows_to_read():
    rows = to_rows([m("1", "Arsenal beat Chelsea 2-0 at home"),
                    m("2", "Arsenal win at Emirates Stadium again"),
                    m("3", "Emirates renews its Arsenal sponsorship deal"),
                    m("4", "Shopping at Mall of the Emirates this weekend")], "Emirates", RULES)
    by_id = {r["id"]: r for r in rows}
    assert set(by_id) == {"2", "3", "4"}                              # "1" has no brand word
    assert by_id["2"]["rule_keep"] == 0 and by_id["4"]["rule_keep"] == 0
    assert by_id["3"]["rule_keep"] == 1 and by_id["3"]["airline_word"]
    assert all(r["is_relevant"] == 0 and r["label_source"] == "query" for r in rows)
    assert needs_reading(by_id["3"]) and not needs_reading(by_id["2"])


def test_dedupe_drops_known_texts_and_repeated_stories():
    rows = to_rows([m("1", "Emirates Palace opens new wing"), m("2", "Emirates Palace opens new wing!"),
                    m("3", "Emirates Palace hires chef")], "Emirates", RULES)
    out = dedupe(rows, known_texts={"emirates palace hires chef"})
    assert [r["id"] for r in out] == ["1"]
