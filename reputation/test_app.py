"""Run: python test_app.py   Opens every page and uses every control. Uses the real model when it is on this computer."""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

from sentiment_model import final_label, model_dir

sys.stdout.reconfigure(encoding="utf-8")
APP = str(Path(__file__).resolve().parent / "app.py")


def ok(at):
    assert not at.exception, at.exception
    return at


def test_label_rule():
    assert [final_label(p) for p in ([.30, .6, .1], [.29, .61, .1], [.1, .2, .7])] == ["negative", "neutral", "positive"]


def test_chart_padding():
    """Streamlit's page crashes on charts when the padding is one number, and AppTest cannot see that."""
    code = Path(APP).read_text(encoding="utf-8")
    assert "padding={" in code and code.count("st.altair_chart(") == 1      # every chart goes through show()


def test_try_text():
    at = ok(AppTest.from_file(APP, default_timeout=100).run())
    if model_dir() is None:
        return
    check = lambda: next(b for b in at.button if b.label == "Check sentiment").click().run()
    ok(check()); assert at.warning                                   # empty text
    for key, want in {"ex_Complaint": "Negative", "ex_Praise": "Positive", "ex_Question": "Neutral"}.items():
        at.button(key=key).click().run(); ok(check())
        print("  ", key, "->", at.subheader[0].value); assert want in at.subheader[0].value


def test_compare():
    at = AppTest.from_file(APP, default_timeout=100).run(); ok(at.sidebar.radio[0].set_value("Compare the airlines").run())
    for source in ("social", "reviews", "news"):
        ok(at.selectbox[0].set_value(source).run()); print("  ", source, [m.value for m in at.metric])
    for brand in ("Qatar Airways", "Etihad"):
        ok(at.radio(key="topic_brand").set_value(brand).run())
    from datetime import date
    ok(at.date_input[0].set_value((date(2026, 12, 14), date(2026, 12, 21))).run())     # days without topics: a clear message, no error
    assert "only ready for texts up to 13 December" in at.info[0].value
    ok(at.date_input[0].set_value((date(2026, 12, 21), date(2026, 12, 21))).run())


def test_alerts():
    at = AppTest.from_file(APP, default_timeout=100).run(); ok(at.sidebar.radio[0].set_value("Reputation alerts").run())
    print("  ", [(m.label, m.value) for m in at.metric[:3]])
    n = len(at.selectbox[0].options)
    for i in range(n):
        ok(at.selectbox[0].set_value(i).run())
        assert int(at.metric[3].delta.split()[0]) == len(at.dataframe[0].value)      # the table shows exactly the negatives counted
    ok(at.toggle[0].set_value(False).run()); print("  ", n, "events,", len(at.selectbox[0].options), "real alerts")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
