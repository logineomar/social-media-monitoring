"""Demo app (MI; the Topics, Audience, Entities, Personas and Evaluation pages are MT's). Run from this folder: streamlit run app.py"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from sentiment_alerts import GROUPS, NEG_THRESHOLD, prepare
from sentiment_model import LABELS, SentimentModel, final_label, model_dir
from topics import LAST_TOPIC_DAY, NOT_AIRLINE, TOPICS

HERE = Path(__file__).resolve().parent
MT_DIR = HERE.parent / "reports" / "analysis"      # Part 2 (MT): precomputed outputs only
MT_TABLES = MT_DIR / "tables"
MT_HOME_OFFSET = {"Emirates": 4, "Qatar Airways": 3, "Etihad": 4}   # Dubai, Doha, Abu Dhabi
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
COLORS = {"negative": "#ec4647", "neutral": "#bdbdbd", "positive": "#257de0"}
BRANDS = ["Emirates", "Qatar Airways", "Etihad"]
SOURCES = {"social": "YouTube comments", "reviews": "App reviews", "news": "News headlines"}
LEVELS = {"HIGH": "#ec4647", "WATCH": "#f2a600", "one channel": "#8c8c8c"}
PAGES = {"Try a text": "💬", "Compare the airlines": "📊", "Reputation alerts": "🚨",
         "Topics": "🧭", "Audience": "👥", "Entities": "🏷️", "Personas & recommendations": "🎯", "Evaluation": "🧪"}   # last five: MT (Part 2)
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


# ---------- Mariam Tarek (MT), Part 2: topics, audience, entities, personas, evaluation ----------
# These pages only read the precomputed outputs in reports/analysis/ (no model, no embeddings).

def mt_file(name):
    return MT_DIR / name


@st.cache_data
def mt_table(name):
    return pd.read_csv(MT_TABLES / name, encoding="utf-8-sig")


def mt_brand(key):
    return st.radio("Airline", BRANDS, horizontal=True, key=key)


def mt_missing(*names):
    missing = [n for n in names if not (MT_TABLES / n).exists()]
    if missing:
        st.warning("Not found in reports/analysis/tables: " + ", ".join(missing) + ". Run `python analyze.py` (or the Kaggle notebook) first.")
    return bool(missing)


def mt_section(text, heading, start_at=None):
    """The markdown under `heading` (### level), up to the next ### or ## heading."""
    if start_at:
        text = text[text.find(start_at):]
    at = text.find(heading + "\n")
    if at < 0:
        return ""
    body = text[at + len(heading) + 1:]
    ends = [i for i in (body.find("\n### "), body.find("\n## ")) if i >= 0]
    return body[:min(ends)].strip() if ends else body.strip()


def mt_topics():
    banner("🧭 Topics", "What each airline's audience talks about: one BERTopic model (30 topics) for the three airlines.")
    if mt_missing("topics.csv", "topic_share_by_brand.csv", "distinctive_topics.csv", "presentation_topics.csv"):
        return
    brand = mt_brand("mt_topics_brand")
    share, topics = mt_table("topic_share_by_brand.csv"), mt_table("topics.csv")
    s = share[share["brand"] == brand]
    known = s[s["topic"] >= 0]
    a, b, c = st.columns(3)
    card(a, "topics", "Topics", len(topics[topics["topic"] >= 0]), "one model for all airlines", delta_color="off", delta_arrow="off")
    card(b, brand.lower().replace(" ", "_"), f"{brand}: biggest topic", f"{known['share_%'].max():.0f}%", known.nlargest(1, "share_%")["topic_label"].iloc[0], delta_color="off", delta_arrow="off")
    card(c, "outliers", "No clear topic", f"{s.loc[s['topic'] < 0, 'share_%'].sum():.1f}%", f"of {brand}'s mentions", delta_color="off", delta_arrow="off")

    st.subheader(f"Topic share for {brand}")
    t = known.nlargest(15, "share_%")
    base = alt.Chart(t).encode(y=alt.Y("topic_label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=330)), x=alt.X("share_%:Q", title="% of the airline's mentions"),
                               tooltip=[alt.Tooltip("topic_label", title="Topic"), alt.Tooltip("share_%", title="%"), alt.Tooltip("rows", title="Mentions")])
    show((base.mark_bar(color="#257de0", cornerRadiusEnd=4, size=18) + base.mark_text(align="left", dx=4).encode(text=alt.Text("share_%:Q", format=".1f"))).properties(height=28 * len(t) + 30))
    st.caption("The 15 biggest topics of this airline. Mentions = YouTube comments and replies, app reviews and news, without low-content comments.")

    st.subheader("Distinctive topics")
    d = mt_table("distinctive_topics.csv")
    st.dataframe(d[d["brand"] == brand][["topic_label", "share_%", "others_mean_%", "lift"]], hide_index=True, width="stretch", column_config={
        "topic_label": st.column_config.TextColumn("Topic", width="large"), "share_%": f"% at {brand}", "others_mean_%": "% at the other two", "lift": "Lift"})
    left = mt_table("topics_left_out.csv") if (MT_TABLES / "topics_left_out.csv").exists() else pd.DataFrame()
    st.caption("Topics that are much more common for this airline than for the other two (lift = its share / the others' mean share). "
               + (f"{len(left)} topics are left out: junk or mostly from one video ({', '.join('T' + left['topic'].astype(str))})." if len(left) else ""))

    st.subheader("Slide heatmap: 15 topics × 3 airlines")
    p = mt_table("presentation_topics.csv").melt(id_vars=["topic", "topic_label", "size", "spread"], value_vars=BRANDS, var_name="brand", value_name="share")
    order = mt_table("presentation_topics.csv")["topic_label"].tolist()
    base = alt.Chart(p).encode(x=alt.X("brand:N", sort=BRANDS, title=None, axis=alt.Axis(orient="top", labelAngle=0)),
                               y=alt.Y("topic_label:N", sort=order, title=None, axis=alt.Axis(labelLimit=330)))
    show((base.mark_rect(stroke="white", strokeWidth=2).encode(color=alt.Color("share:Q", scale=alt.Scale(scheme="blues"), legend=None),
                                                              tooltip=[alt.Tooltip("topic_label", title="Topic"), alt.Tooltip("brand", title="Airline"), alt.Tooltip("share", title="% of mentions")])
          + base.mark_text(fontSize=12).encode(text=alt.Text("share:Q", format=".1f"), color=alt.condition("datum.share > 8", alt.value("white"), alt.value("#14263d"))))
         .properties(height=30 * len(order) + 40))
    st.caption("% of each airline's mentions in each topic. The 15 topics that differ most between the airlines (size 100+, not mostly Arabic, not left out).")

    if (MT_TABLES / "sentiment_by_topic.csv").exists():
        st.subheader("Sentiment per topic")
        x = mt_table("sentiment_by_topic.csv")
        x = x[(x["brand"] == brand) & (x["topic"] >= 0) & (x["rows"] >= MIN_TOPIC_TEXTS)]
        if len(left):
            x = x[~x["topic"].isin(left["topic"])]
        x = x.nlargest(12, "rows")
        m = x.melt(id_vars=["topic_label", "rows"], value_vars=[f"{l}_%" for l in LABELS], var_name="sentiment", value_name="share")
        m["sentiment"] = m["sentiment"].str[:-2]
        m["order"] = m["sentiment"].map({l: i for i, l in enumerate(LABELS)})
        show(alt.Chart(m).mark_bar(size=18, stroke="white", strokeWidth=1).encode(
            y=alt.Y("topic_label:N", sort=x.sort_values("negative_%", ascending=False)["topic_label"].tolist(), title=None,
                    axis=alt.Axis(labelLimit=330, labelOverlap=False, labelPadding=6)),
            x=alt.X("share:Q", title="% of the topic's mentions", scale=alt.Scale(domain=[0, 100], nice=False, clamp=True)), order="order:Q",
            color=alt.Color("sentiment:N", title=None, scale=alt.Scale(domain=LABELS, range=list(COLORS.values())), legend=alt.Legend(orient="bottom")),
            tooltip=[alt.Tooltip("topic_label", title="Topic"), alt.Tooltip("sentiment", title="Sentiment"), alt.Tooltip("share", title="%"), alt.Tooltip("rows", title="Mentions")]
        ).properties(height=alt.Step(32)))
        st.caption(f"Sentiment labels from Part 3 (MI), joined on brand + id; {int(x['rows'].sum()):,} mentions in the {len(x)} biggest topics shown, most negative first. "
                   "Junk and single-video topics are left out, as in the distinctive table.")

    st.subheader("All topics")
    tt = topics[topics["topic"] >= 0].merge(s[["topic", "share_%"]].rename(columns={"share_%": "brand_share"}), on="topic", how="left")
    tt["left_out"] = tt["topic"].isin(left["topic"]) if len(left) else False
    st.dataframe(tt[["label", "size", "share_%", "brand_share", "keybert_words", "left_out"]], hide_index=True, width="stretch", column_config={
        "label": st.column_config.TextColumn("Topic", width="medium"), "size": "Mentions", "share_%": "% of all", "brand_share": f"% at {brand}",
        "keybert_words": st.column_config.TextColumn("Top words", width="large"), "left_out": "Left out"})


def mt_audience():
    banner("👥 Audience", "Where and when each airline's audience is active, and which channels lead the conversation.")
    if mt_missing("brand_overview.csv", "comments_by_hour_utc.csv", "comments_by_weekday.csv", "by_channel.csv", "engagement_by_content_type.csv"):
        return
    brand = mt_brand("mt_audience_brand")
    o = mt_table("brand_overview.csv").set_index("brand").loc[brand]
    a, b, c, d = st.columns(4)
    card(a, brand.lower().replace(" ", "_"), "Audience comments", f"{int(o['audience_comments_replies']):,}", "YouTube comments and replies", delta_color="off", delta_arrow="off")
    card(b, "official", "On the official channel", f"{o['official_channel_%']:.0f}%", "the rest is on other creators", delta_color="off", delta_arrow="off")
    card(c, "arabic", "In Arabic", f"{o['arabic_audience_%']:.0f}%", "of audience comments", delta_color="off", delta_arrow="off")
    card(d, "peak", "Busiest hours", str(o["peak_local"]).split(" ")[0], f"home time ({str(o['peak_local']).split(' ', 1)[-1].strip('()')})", delta_color="off", delta_arrow="off")

    st.subheader("When: YouTube comments by hour")
    h = mt_table("comments_by_hour_utc.csv")
    h = h[h["brand"] == brand].assign(local=lambda x: (x["hour"] + MT_HOME_OFFSET[brand]) % 24)
    show(alt.Chart(h).mark_bar(color="#257de0", cornerRadiusEnd=3).encode(
        x=alt.X("local:O", title=f"Hour of the day, home time (UTC+{MT_HOME_OFFSET[brand]})"), y=alt.Y("comments:Q", title="Comments"),
        tooltip=[alt.Tooltip("local", title="Hour"), "comments"]).properties(height=240))
    w = mt_table("comments_by_weekday.csv")
    w = w[w["brand"] == brand]
    show(alt.Chart(w).mark_bar(color="#1d5fae", cornerRadiusEnd=3, size=34).encode(
        x=alt.X("weekday:N", sort=WEEKDAYS, title=None), y=alt.Y("comments:Q", title="Comments"), tooltip=["weekday", "comments"]).properties(height=220))
    st.caption("Each video's first 48 hours are skipped, so the creator's upload time does not decide the peak. Weekdays are UTC days.")

    st.subheader("When, per platform")
    rows = [{"platform": "YouTube (audience comments)", "busiest 3 hours (home time)": str(o["peak_local"]).split(" ")[0], "busiest day": o["busiest_day"], "countries": "worldwide"}]
    if (MT_TABLES / "insights_store_timing.csv").exists():
        st_ = mt_table("insights_store_timing.csv")
        for r in st_[st_["brand"] == brand].itertuples():
            rows.append({"platform": {"google_play": "Google Play reviews", "app_store": "App Store reviews"}.get(r.source, r.source),
                         "busiest 3 hours (home time)": r.peak_local, "busiest day": r.busiest_day, "countries": r.countries})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Who: top YouTube channels")
    ch = mt_table("by_channel.csv")
    ch = ch[(ch["brand"] == brand) & (ch["source"] == "youtube") & (ch["audience_comments"] > 0)].nlargest(10, "audience_comments")
    ch["who"] = ch["official"].map({True: "official channel", False: "independent creator"})
    show(alt.Chart(ch).mark_bar(cornerRadiusEnd=4, size=20).encode(
        y=alt.Y("channel:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)), x=alt.X("audience_comments:Q", title="Audience comments"),
        color=alt.Color("who:N", title=None, scale=alt.Scale(domain=["official channel", "independent creator"], range=["#f47230", "#257de0"]), legend=alt.Legend(orient="bottom")),
        tooltip=["channel", "audience_comments", alt.Tooltip("popular_%", title="% with 10+ likes"), alt.Tooltip("ar_share", title="% Arabic")]
    ).properties(height=30 * len(ch) + 40))
    st.dataframe(ch[["channel", "audience_comments", "popular_%", "ar_share", "videos", "official"]], hide_index=True, width="stretch", column_config={
        "channel": "Channel", "audience_comments": "Audience comments", "popular_%": "% with 10+ likes", "ar_share": "% Arabic", "videos": "Videos", "official": "Official"})
    st.caption("Comments were collected up to a fixed number per video, so this shows where the talk happens, not exact audience size. "
               "Rank creators by '% with 10+ likes', not total likes: one viral comment can hold half of a video's likes.")

    st.subheader("Engagement by content type")
    e = mt_table("engagement_by_content_type.csv")
    st.dataframe(e[e["brand"] == brand].drop(columns="brand"), hide_index=True, width="stretch", column_config={"popular_%": "% with 10+"})
    st.caption("Compare one kind across the airlines, not kinds with each other: likes, 'helpful' votes and news are different units.")


def mt_entities():
    banner("🏷️ Entities", "People, places, organisations and products the audience names (multilingual NER plus a product list).")
    if mt_missing("top_entities_by_brand.csv"):
        return
    brand = mt_brand("mt_entities_brand")
    e = mt_table("top_entities_by_brand.csv")
    e = e[e["brand"] == brand]
    names = {"PER": "People", "LOC": "Places", "PRODUCT": "Products", "ORG": "Organisations"}
    for col, (typ, name) in zip([*st.columns(2), *st.columns(2)], names.items()):
        x = e[e["type"] == typ].nlargest(10, "mentions")
        with col:
            st.subheader(name)
            if x.empty:
                st.info("None found.")
                continue
            base = alt.Chart(x).encode(y=alt.Y("entity:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)), x=alt.X("mentions:Q", title="Mentions"), tooltip=["entity", "mentions"])
            show((base.mark_bar(color="#257de0", cornerRadiusEnd=4, size=16) + base.mark_text(align="left", dx=4).encode(text="mentions:Q")).properties(height=26 * len(x) + 30))
    ner = (mt_json("eval_summary.json") or {}).get("ner", {})
    st.caption(f"The airline's own name and religious phrases are left out of the counts. Each mention counts once."
               + (f" On 60 hand-labelled test mentions the NER scores F1 {ner['f1']:.2f} (precision {ner['precision']:.2f}, recall {ner['recall']:.2f})." if ner.get("labelled") else ""))


@st.cache_data
def mt_json(name):
    path = MT_TABLES / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data
def mt_text(name):
    path = mt_file(name)
    return path.read_text(encoding="utf-8") if path.exists() else ""


def mt_personas():
    banner("🎯 Personas & recommendations", "Who the audience is, where it is, and what to do about it on each platform.")
    if mt_missing("insights_personas.csv"):
        return
    brand = mt_brand("mt_personas_brand")
    p = mt_table("insights_personas.csv")
    p = p[p["brand"] == brand]
    names = {"aviation_enthusiasts": "Cabin & creator watchers", "app_users": "App users", "arabic_speakers": "Arabic-speaking audience", "sports_fans": "Sports fans"}
    for col, (key, name) in zip(st.columns(4), names.items()):
        r = p[p["persona"] == key]
        if len(r):
            card(col, f"persona_{key}", name, f"{r['share_of_audience_%'].iloc[0]:.0f}%", f"{int(r['rows'].iloc[0]):,} of {int(r['audience_rows'].iloc[0]):,}", delta_color="off", delta_arrow="off")
    st.caption("Share of the airline's audience (YouTube comments and replies plus app reviews). Personas can overlap. "
               "'Sports fans' is mostly one news video (Etihad and Man City), so it is an event, not a stable group.")
    t = p.assign(persona=p["persona"].map(names).fillna(p["persona"]))
    st.dataframe(t[["persona", "share_of_audience_%", "youtube_%", "google_play_%", "app_store_%", "arabic_%", "top_topics", "top_channels"]], hide_index=True, width="stretch", column_config={
        "persona": "Persona", "share_of_audience_%": "% of audience", "youtube_%": "% YouTube", "google_play_%": "% Google Play", "app_store_%": "% App Store",
        "arabic_%": "% Arabic", "top_topics": st.column_config.TextColumn("Top topics", width="large"), "top_channels": st.column_config.TextColumn("Top channels", width="medium")})

    text = mt_text("audience_insights.md")
    recs = mt_section(text, f"### {brand}", start_at="## 5. Recommendations")
    if recs:
        st.subheader(f"Recommendations for {brand}")
        st.markdown(recs)
    platform = mt_section(text, "### Per platform", start_at="## 5. Recommendations")
    if platform:
        with st.expander("Recommendations per platform (all airlines)"):
            st.markdown(platform)
    st.caption("From reports/analysis/audience_insights.md; the names in brackets are the tables each claim comes from.")


def mt_evaluation():
    banner("🧪 Evaluation", "How good the topics and entities are: automatic coherence, and hand-checked samples of 60 test mentions each.")
    if mt_missing("model_comparison.csv"):
        return
    summary = mt_json("eval_summary.json") or {}
    mc = mt_table("model_comparison.csv")
    tc, ner = summary.get("topic_check", {}), summary.get("ner", {})
    a, b, c = st.columns(3)
    card(a, "bertopic", "BERTopic coherence (c_v, test)", f"{mc['c_v_test'].iloc[0]:.3f}", f"NPMI {mc['c_npmi_test'].iloc[0]:.3f}", delta_color="off", delta_arrow="off")
    if tc.get("labelled"):
        card(b, "topic_check", "Mentions in a sensible topic", f"{tc['sensible_%']:.0f}%", f"{tc['sensible']} of {tc['labelled']} checked by hand", delta_color="off", delta_arrow="off")
    if ner.get("labelled"):
        card(c, "ner", "NER F1 (exact match)", f"{ner['f1']:.2f}", f"precision {ner['precision']:.2f}, recall {ner['recall']:.2f}", delta_color="off", delta_arrow="off")

    st.subheader("BERTopic vs LDA on the test split")
    m = mc.melt(id_vars=["model"], value_vars=["c_v_test", "c_npmi_test"], var_name="metric", value_name="value")
    m["metric"] = m["metric"].map({"c_v_test": "c_v (0 to 1)", "c_npmi_test": "NPMI (-1 to 1)"})
    show(alt.Chart(m).mark_bar(size=16, cornerRadiusEnd=3).encode(
        y=alt.Y("model:N", title=None, axis=alt.Axis(labelLimit=260)), yOffset="metric:N", x=alt.X("value:Q", title="Coherence (higher is better)"),
        color=alt.Color("metric:N", title=None, scale=alt.Scale(range=["#257de0", "#f47230"]), legend=alt.Legend(orient="bottom")),
        tooltip=["model", "metric", alt.Tooltip("value", format=".3f")]).properties(height=260))
    st.dataframe(mc, hide_index=True, width="stretch")
    st.caption("Both models were fitted on the train split. LDA scores higher on c_v, BERTopic on NPMI; coherence only measures word co-occurrence, which is why topics were also checked by hand.")

    st.subheader("BERTopic variants")
    if (MT_TABLES / "bertopic_variant_sweep_96462db.csv").exists():
        g = mt_table("bertopic_variant_sweep_96462db.csv")
        st.dataframe(g, hide_index=True, width="stretch", column_config={"largest_topic_%": "Largest topic %", "c_v_val": "c_v (val)", "c_npmi_val": "NPMI (val)"})
    if (MT_TABLES / "bertopic_variant_fixed.csv").exists():
        f = mt_table("bertopic_variant_fixed.csv").iloc[0]
        st.caption(f"Grid of run 96462db, chosen on val. No variant met the 15% limit for the largest topic, so the variant with the best val coherence was fixed: "
                   f"{f['variant']}, N = {int(f['nr_topics'])} (c_v {f['c_v_val']:.3f}, largest topic {f['largest_topic_%']:.1f}%).")

    st.subheader("Hand check of topic assignments")
    if tc.get("labelled"):
        c1, c2 = st.columns(2)
        with c1:
            st.dataframe(mt_table("eval_topic_by_airline.csv"), hide_index=True, width="stretch", column_config={"brand": "Airline", "sensible_%": "% sensible"})
        with c2:
            st.dataframe(mt_table("eval_topic_by_length.csv"), hide_index=True, width="stretch", column_config={"words": "Words in the mention", "sensible_%": "% sensible"})
        with st.expander("Per topic"):
            st.dataframe(mt_table("eval_topic_by_topic.csv"), hide_index=True, width="stretch")
        best = tc.get("most_suggested_better_topic")
        st.caption(f"{tc['sensible']} of {tc['labelled']} test mentions sit in a topic that makes sense."
                   + (f" Most suggested better topic: {best['topic_label']} ({best['times']} times)." if best else "")
                   + " Clear themes (login, easy to use) are near-perfect; long mentions that mix several themes are the weakest.")
    else:
        st.info("The topic sheet is not scored yet: run `python evaluate.py`.")

    st.subheader("NER against hand-labelled entities")
    if ner.get("labelled"):
        c1, c2 = st.columns(2)
        with c1:
            st.dataframe(mt_table("eval_ner_by_type.csv"), hide_index=True, width="stretch")
        with c2:
            st.dataframe(mt_table("eval_ner_by_airline.csv"), hide_index=True, width="stretch", column_config={"brand": "Airline"})
        ag = ner.get("ai_agreement") or {}
        st.caption(f"{ner['labelled']} test mentions; exact match on entity and type. "
                   + (f"Labels were AI-suggested from the text, then checked row by row by a person, who changed {ag['differ']} of {ag['labelled']} rows." if ag else ""))
    else:
        st.info("The NER sheet is not scored yet: run `python evaluate.py`.")


st.markdown(CSS, unsafe_allow_html=True)
st.sidebar.title("✈️ Airline reputation monitor")
page = st.sidebar.radio("Page", list(PAGES), format_func=lambda p: f"{PAGES[p]}  {p}", label_visibility="collapsed")
st.sidebar.caption("Emirates, Qatar Airways and Etihad. NLP course project.")
if page == "Try a text":
    try_text()
elif page == "Compare the airlines":
    compare(get_data())
elif page == "Reputation alerts":
    alerts(get_data())
elif page == "Topics":
    mt_topics()
elif page == "Audience":
    mt_audience()
elif page == "Entities":
    mt_entities()
elif page == "Personas & recommendations":
    mt_personas()
elif page == "Evaluation":
    mt_evaluation()
