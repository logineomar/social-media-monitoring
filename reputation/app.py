"""Demo app (MI). Run from this folder: streamlit run app.py"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from sentiment_alerts import GROUPS, NEG_THRESHOLD, prepare
from sentiment_model import LABELS, SentimentModel, final_label, model_dir
from topics import LAST_TOPIC_DAY, NOT_AIRLINE, TOPICS

HERE = Path(__file__).resolve().parent
COLORS = {"negative": "#ec4647", "neutral": "#bdbdbd", "positive": "#257de0"}
BRANDS = ["Emirates", "Qatar Airways", "Etihad"]
SOURCES = {"social": "YouTube comments", "reviews": "App reviews", "news": "News headlines"}
LEVELS = {"HIGH": "#ec4647", "WATCH": "#f2a600", "one channel": "#8c8c8c"}
PAGES = {"Try a text": "💬", "Compare the airlines": "📊", "Reputation alerts": "🚨"}
MIN_TOPIC_TEXTS = 10
CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1150px}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #0f2f57, #1d5fae)}
[data-testid="stSidebar"] * {color: #ffffff}
[data-testid="stSidebar"] [role="radiogroup"] label {padding: .55rem .8rem; border-radius: 10px; width: 100%}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background: rgba(255,255,255,.12)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background: rgba(255,255,255,.22); font-weight: 600}
.st-key-banner {background: linear-gradient(100deg, #0f2f57, #257de0); border-radius: 16px; padding: 1.3rem 1.6rem}
.st-key-banner h2, .st-key-banner p {color: #ffffff; padding: 0; margin: 0}
[class*="st-key-card_"] {background: #ffffff; border-radius: 14px; padding: 1rem 1.2rem; box-shadow: 0 1px 6px rgba(20,38,61,.10); border-top: 5px solid #b8c4d3}
.st-key-card_emirates {border-top-color: #257de0} .st-key-card_qatar_airways {border-top-color: #f47230} .st-key-card_etihad {border-top-color: #00b894}
.st-key-card_high {border-top-color: #ec4647} .st-key-card_watch {border-top-color: #f2a600} .st-key-card_one {border-top-color: #8c8c8c}
.st-key-result_negative {background: #fdecec; border-left: 7px solid #ec4647} .st-key-result_neutral {background: #eceff3; border-left: 7px solid #8c97a5}
.st-key-result_positive {background: #e6f1fd; border-left: 7px solid #257de0}
[class*="st-key-result_"] {border-radius: 14px; padding: 1rem 1.3rem}
[data-testid="stVegaLiteChart"] {background: #ffffff; border-radius: 14px; overflow: hidden; box-shadow: 0 1px 6px rgba(20,38,61,.08)}
.stButton button {border-radius: 10px}
textarea {unicode-bidi: plaintext; font-size: 1.05rem !important}
</style>
"""
EXAMPLES = {"Complaint": "My flight was cancelled and nobody from customer service answered me for three days.",
            "Praise": "الطيران ممتاز والطاقم محترم جدا ❤", "Question": "Which terminal does Emirates use in London?",
            "Mixed": "The seat was comfortable but the food was cold and the staff were rude.",
            "Arabic complaint": "الخدمة سيئة جدا والرحلة تأخرت خمس ساعات", "News headline": "Emirates cancels all flights to Riyadh after airport closure"}

st.set_page_config(page_title="Airline reputation monitor", page_icon="✈️", layout="wide")


def banner(title, text):
    with st.container(key="banner"):
        st.header(title)
        st.write(text)


def show(chart):
    st.altair_chart(chart.properties(padding={"left": 14, "right": 14, "top": 14, "bottom": 14}).configure(background="#ffffff"), width="stretch")


def card(column, key, *metric, **options):
    with column.container(key=f"card_{key}"):
        st.metric(*metric, **options)


@st.cache_resource(show_spinner="Loading the model (only the first time)...")
def get_model(path):
    return SentimentModel(path)


@st.cache_data(show_spinner="Loading the data...")
def get_data():
    d = prepare(pd.read_csv(HERE / "results_new_days/mentions_final_sentiment.csv", encoding="utf-8-sig", low_memory=False))
    kind_to_group = {k: g for g, v in GROUPS.items() for k in v["kinds"]}
    d["group"] = d["kind"].map(kind_to_group)
    t = pd.read_csv(HERE / "mt_topics.csv", encoding="utf-8-sig", usecols=["brand", "id", "topic"])
    d = d[d["group"].notna()].merge(t, on=["brand", "id"], how="left")
    return d[["brand", "group", "date", "channel", "lang", "engagement", "text_sentiment", "final_sentiment", "prob_negative", "neg", "topic", "batch"]]


@st.cache_data
def get_events():
    dates = ["from", "to", "event_start", "event_end"]
    e = [pd.read_csv(HERE / f / "alerts.csv", encoding="utf-8-sig", parse_dates=dates).assign(new_days=f == "results_new_days")
         for f in ("results", "results_new_days")]
    return pd.concat(e, ignore_index=True).sort_values("to", ascending=False).reset_index(drop=True)


def try_text():
    banner("💬 Try a text", "Write a comment, review or headline in English or Arabic. The model says if its tone is negative, neutral or positive.")
    path = model_dir()
    if path is None:
        st.error("The model was not found. Put the folder `xlmr_final` inside a folder called `models` next to the project folder.")
        return
    st.session_state.setdefault("text", "")
    st.write("**Try an example**")
    for c, (name, ex) in zip([*st.columns(3), *st.columns(3)], EXAMPLES.items()):
        if c.button(name, key=f"ex_{name}", width="stretch"):
            st.session_state["text"] = ex
    text = st.text_area("Text", key="text", height=110, max_chars=2000)
    if not st.button("Check sentiment", type="primary"):
        return
    if not text.strip():
        st.warning("Please write a text first.")
        return
    p = get_model(str(path)).predict([text])[0]
    label = final_label(p)
    icon = {"negative": "🔴", "neutral": "⚪", "positive": "🔵"}[label]
    with st.container(key=f"result_{label}"):
        st.subheader(f"{icon} {label.capitalize()}")
        st.write({"negative": "This sounds like a complaint or bad news.", "neutral": "This has no clear good or bad tone.",
                  "positive": "This sounds like praise or good news."}[label])
    t = pd.DataFrame({"sentiment": LABELS, "probability": p})
    base = alt.Chart(t).encode(y=alt.Y("sentiment:N", sort=LABELS, title=None), x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1.08]), axis=None))
    show((base.mark_bar(size=24, cornerRadiusEnd=4).encode(color=alt.Color("sentiment:N", scale=alt.Scale(domain=LABELS, range=list(COLORS.values())), legend=None))
                     + base.mark_text(align="left", dx=5, fontWeight="bold").encode(text=alt.Text("probability:Q", format=".0%"))).properties(height=130))
    if label == "negative" and p.argmax() != 0:
        st.info(f"Another label has a higher probability, but a text counts as negative from {NEG_THRESHOLD:.0%}, so fewer complaints are missed.")
    st.caption("The model reads tone, not who the text is about. On the 200 test texts it was right 72.5% of the time, and sarcasm is hard for it.")


def compare(d):
    banner("📊 Compare the airlines", "How people feel about Emirates and its two competitors.")
    c1, c2 = st.columns(2)
    group = c1.selectbox("Source", list(SOURCES), format_func=SOURCES.get)
    lo, hi = d["date"].min().date(), d["date"].max().date()
    period = c2.date_input("Period (day the text was written)", (lo, hi), min_value=lo, max_value=hi)
    if len(period) != 2:
        st.info("Choose an end date too.")
        return
    g = d[(d["group"] == group) & d["date"].between(*map(pd.Timestamp, period))]
    if g.empty:
        st.info("There are no texts in this period.")
        return
    for c, b in zip(st.columns(3), BRANDS):
        x = g[g["brand"] == b]
        card(c, b.lower().replace(" ", "_"), f"{b}: negative", f"{x['neg'].mean():.0%}" if len(x) else "–", f"{len(x):,} texts", delta_color="off", delta_arrow="off")
    n = g.groupby(["brand", "final_sentiment"]).size().rename("texts").reset_index()
    n["share"] = n["texts"] / n.groupby("brand")["texts"].transform("sum")
    n["order"] = n["final_sentiment"].map({l: i for i, l in enumerate(LABELS)})
    show(alt.Chart(n).mark_bar(size=38, stroke="white", strokeWidth=2).encode(
        y=alt.Y("brand:N", sort=BRANDS, title=None), x=alt.X("share:Q", axis=alt.Axis(format="%"), title="Share of texts"), order="order:Q",
        color=alt.Color("final_sentiment:N", title=None, scale=alt.Scale(domain=LABELS, range=list(COLORS.values())), legend=alt.Legend(orient="bottom")),
        tooltip=[alt.Tooltip("brand", title="Airline"), alt.Tooltip("final_sentiment", title="Sentiment"), alt.Tooltip("share", format=".0%"), "texts"]
    ).properties(height=300))
    st.caption("Compare airlines inside one source only: app reviews are much more negative than comments, so mixing them is misleading. "
               "This page includes texts collected up to 21 December, so numbers can differ by about a point from the 13 December charts.")

    st.subheader("What do people complain about?")
    brand = st.radio("Airline", BRANDS, horizontal=True, key="topic_brand")
    x = g[g["brand"] == brand]
    known = x[(x["topic"] >= 0) & ~x["topic"].isin(NOT_AIRLINE)]
    t = known.groupby("topic")["neg"].agg(negatives="sum", texts="size", share="mean").query("texts >= @MIN_TOPIC_TEXTS and negatives > 0").reset_index()
    if pd.Timestamp(period[0]) > pd.Timestamp(LAST_TOPIC_DAY):
        st.info("Topics are only ready for texts up to 13 December. Choose an earlier start date to see them. The negative texts below still work.")
    elif t.empty:
        st.info(f"There are too few texts per topic for this choice (at least {MIN_TOPIC_TEXTS} needed). Try a longer period or another source.")
    else:
        t["name"] = t["topic"].map(TOPICS); t["label"] = [f"{s:.0%}  ({n} of {k})" for s, n, k in zip(t["share"], t["negatives"], t["texts"])]
        t = t.nlargest(8, "share")
        base = alt.Chart(t).encode(y=alt.Y("name:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260, labelFontSize=13)),
                                   x=alt.X("share:Q", axis=None, scale=alt.Scale(domain=[0, 1.25])),
                                   tooltip=[alt.Tooltip("name", title="Topic"), alt.Tooltip("share", format=".0%"), "negatives", "texts"])
        show((base.mark_bar(color=COLORS["negative"], cornerRadiusEnd=4, size=22) + base.mark_text(align="left", dx=6, fontSize=12).encode(text="label:N"))
                        .properties(height=38 * len(t) + 30))
        st.caption("How many texts in each topic are negative. Topics by Mariam (MT), up to 13 December. Topics that are not about the airline are left out. "
                   "In her check of 60 texts, 34 were in a sensible topic, so read these as a guide.")
    bad = x[x["neg"]].sort_values("engagement", ascending=False).head(20)
    with st.expander(f"Read the most liked negative texts about {brand} ({len(bad)})"):
        st.dataframe(bad[["date", "channel", "text_sentiment"]], hide_index=True, width="stretch", column_config={
            "date": st.column_config.DateColumn("Date", format="D MMM YYYY"), "channel": "Channel", "text_sentiment": st.column_config.TextColumn("Text", width="large")})


def alerts(d):
    banner("🚨 Reputation alerts", "Days when an airline got unusually many negative texts.")
    e = get_events()
    real = e["level"].isin(["HIGH", "WATCH"])
    a, b, c = st.columns(3)
    card(a, "high", "🔴 High alerts", int((e["level"] == "HIGH").sum())); card(b, "watch", "🟠 Watch alerts", int((e["level"] == "WATCH").sum()))
    card(c, "one", "⚪ One channel only", int((~real).sum()), help="A spike caused by one loud video or outlet. It is shown but does not count as an alert.")
    st.caption("June to 21 December 2026, by the day texts were written. Collection started on 7 December, so earlier alerts were found in past data, not live.")
    if not st.toggle("Also show one-channel spikes", value=True):
        e = e[real].reset_index(drop=True)
    e["source"] = e["group"].map(SOURCES)
    show(alt.Chart(e).mark_point(size=190, filled=True, opacity=1).encode(
        x=alt.X("to:T", title=None, scale=alt.Scale(domain=["2026-06-01", "2026-12-31"])), y=alt.Y("brand:N", sort=BRANDS, title=None, scale=alt.Scale(domain=BRANDS)),
        color=alt.Color("level:N", title=None, scale=alt.Scale(domain=list(LEVELS), range=list(LEVELS.values())), legend=alt.Legend(orient="bottom")),
        shape=alt.Shape("level:N", title=None, scale=alt.Scale(domain=list(LEVELS), range=["diamond", "circle", "square"])),
        tooltip=[alt.Tooltip("brand", title="Airline"), alt.Tooltip("level", title="Level"), alt.Tooltip("source", title="Source"), alt.Tooltip("to:T", title="Date"), "negatives", "texts"]
    ).properties(height=190))
    pick = st.selectbox("Open one", e.index, format_func=lambda i: f"{e.at[i, 'to']:%d %b} · {e.at[i, 'brand']} · {e.at[i, 'source']} · {e.at[i, 'level']}")
    r = e.loc[pick]
    a, b, c = st.columns(3)
    card(a, "negative", "Negative", f"{r['negative_share']:.0%}", f"{r['negatives']} of {r['texts']} texts", delta_color="off", delta_arrow="off")
    card(b, "normal", "Normal level", f"{r['normal_share']:.0%}", "the 28 days before", delta_color="off", delta_arrow="off")
    card(c, "source", "Biggest source of negatives", f"{r['top_channel_share']:.0%}", str(r["top_channel"]), delta_color="off", delta_arrow="off")
    if not r["new_days"]:
        d = d[d["batch"] != "new"]          # older alerts were found in the 13 December version
    x = d[(d["brand"] == r["brand"]) & (d["group"] == r["group"]) & d["neg"] & d["date"].between(r["from"], r["to"])]
    x = x.sort_values("engagement", ascending=False)[["date", "channel", "text_sentiment", "prob_negative"]]
    st.write(f"**The {len(x)} negative texts behind it**, most liked first")
    st.dataframe(x, hide_index=True, width="stretch", column_config={
        "date": st.column_config.DateColumn("Date", format="D MMM"), "channel": "Channel", "text_sentiment": st.column_config.TextColumn("Text", width="large"),
        "prob_negative": st.column_config.NumberColumn("Negative probability", format="percent")})


st.markdown(CSS, unsafe_allow_html=True)
st.sidebar.title("✈️ Airline reputation monitor")
page = st.sidebar.radio("Page", list(PAGES), format_func=lambda p: f"{PAGES[p]}  {p}", label_visibility="collapsed")
st.sidebar.caption("Emirates, Qatar Airways and Etihad. NLP course project.")
if page == "Try a text":
    try_text()
elif page == "Compare the airlines":
    compare(get_data())
else:
    alerts(get_data())
