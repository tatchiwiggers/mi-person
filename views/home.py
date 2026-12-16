import altair as alt
import pandas as pd
import streamlit as st

from mi_person.catalog import SENTIMENT_EMOJI, TIP, VERDICT, label
from mi_person.predict import analyze, explain
from mi_person.ui import (GROUP_COLORS, GROUP_ORDER, INK, INK_2, SENTIMENT_COLORS, SENTIMENT_ORDER, color,
                          emotion_cards, group_of, highlighted_text, models, sentiment_meter, show)

EXAMPLES = {
    "🙏🏽 Grateful": "Thank you so much for helping me move, I honestly couldn't have done it without you!",
    "🙄 Annoyed": "Third time this week the bus didn't show up. I'm so done with this.",
    "😮 Surprised": "Wait, she actually said yes?? I did not see that coming at all.",
    "😰 Worried": "I haven't heard back from the doctor yet and I'm getting really nervous.",
    "😔 Let down": "I was really looking forward to the concert, but they cancelled it an hour before. Not happy.",
    "🫥 Neutral": "The meeting has been moved to Thursday at 10am in room 4.",
}


def use_example():
    choice = st.session_state.example
    if choice:
        st.session_state.text = st.session_state.analyzed = EXAMPLES[choice]


def strength(ratio: float) -> str:
    return "strong" if ratio >= 1.5 else "clear" if ratio >= 1.15 else "slight"


st.session_state.setdefault("text", EXAMPLES["🙏🏽 Grateful"])
st.session_state.setdefault("analyzed", st.session_state.text)

st.title("mi-person")
st.markdown("### say the right thing at the right time")
st.write(
    "Paste a message, a review, a tweet or a chat. **mi-person** tells you how the person feels, which "
    "emotions come through, which words give it away, and how you might reply."
)

st.pills("Try an example", list(EXAMPLES), key="example", on_change=use_example)
with st.form("analyze", border=False):
    st.text_area("Your text", key="text", height=110, max_chars=1000,
                 placeholder="Type or paste an English text…")
    if st.form_submit_button("Do the magic 🪄", type="primary"):
        st.session_state.analyzed = st.session_state.text

text = st.session_state.analyzed.strip()
if not text:
    st.info("Type a text above and click **Do the magic 🪄**.")
    st.stop()

m = models()
result = analyze(text, m)
probs = result["sentiment_probabilities"]
sentiment = result["sentiment"]
emotions = result["emotions"]
emotions["ratio"] = (emotions["score"] / emotions["threshold"]).round(3)

# --- Verdict --------------------------------------------------------------------------
st.divider()
box = {"positive": st.success, "neutral": st.warning, "negative": st.error}[sentiment]
box(f"**{SENTIMENT_EMOJI[sentiment]} {VERDICT[sentiment]}**  \n"
    f"mi-person is {probs[sentiment]:.0%} sure about this.", icon=None)

show(sentiment_meter(probs))
st.caption(" · ".join(f"{SENTIMENT_EMOJI[s]} {s} {probs[s]:.0%}" for s in SENTIMENT_ORDER))

# --- Emotions -------------------------------------------------------------------------
detected = emotions[emotions["detected"]]
st.subheader("Emotions detected")
if detected.empty:
    closest = emotions.iloc[0]
    st.write(f"No emotion clearly stood out. The closest was {label(closest['emotion'])}.")
else:
    emotion_cards([{"emotion": r.emotion, "note": strength(r.ratio)} for r in detected.itertuples()])

st.subheader("💬 How to reply")
for r in (detected.head(2) if not detected.empty else emotions.head(1)).itertuples():
    st.info(f"**{label(r.emotion)}**: {TIP[r.emotion]}")

# --- Words ----------------------------------------------------------------------------
st.subheader("🔍 Which words gave it away")
words = explain(text, m)
highlighted_text(text, words)
st.caption("Green words pull toward **positive**, red words toward **negative**. "
           "The stronger the tint, the stronger the pull. Hover a word for its number.")

top = (words.assign(key=words["word"].str.lower()).groupby("key", as_index=False)
       .agg(word=("word", "first"), push=("push", "sum")))
top = top[top["push"].abs() >= 0.05]
top = top.reindex(top["push"].abs().sort_values(ascending=False).index).head(10)
if not top.empty:
    top["direction"] = top["push"].map(lambda p: "toward positive" if p > 0 else "toward negative")
    top["align"] = top["push"].map(lambda p: "left" if p > 0 else "right")
    order = top.sort_values("push", ascending=False)["word"].tolist()
    reach = max(top["push"].abs().max() * 1.25, 0.5)
    y = alt.Y("word:N", sort=order, title=None, axis=alt.Axis(labelColor=INK, labelFontSize=13))
    base = alt.Chart(top).encode(y=y, tooltip=["word", alt.Tooltip("push:Q", format="+.2f"), "direction"])
    show(
        (
            base.mark_bar(cornerRadiusEnd=4, height=16).encode(
                x=alt.X("push:Q", title="Pull on the verdict (negative ← → positive)",
                        scale=alt.Scale(domain=[-reach, reach])),
                color=alt.Color("direction:N",
                                scale=alt.Scale(domain=["toward positive", "toward negative"],
                                                range=[SENTIMENT_COLORS["positive"], SENTIMENT_COLORS["negative"]]),
                                legend=alt.Legend(title=None, orient="top")))
            + alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=INK_2).encode(x="x:Q")
            + base.transform_filter("datum.push > 0").mark_text(align="left", dx=5, color=INK_2, fontSize=11)
            .encode(x="push:Q", text=alt.Text("push:Q", format="+.2f"))
            + base.transform_filter("datum.push < 0").mark_text(align="right", dx=-5, color=INK_2, fontSize=11)
            .encode(x="push:Q", text=alt.Text("push:Q", format="+.2f"))
        ).properties(height=max(26 * len(top), 80))
    )

# --- All emotions ---------------------------------------------------------------------
st.subheader("📊 All emotions, side by side")
st.caption(
    "Each emotion has its own detector with its own bar to clear. 1.0 is the detection line: an emotion "
    "counts as detected once it crosses it. Values are relative to each detector's line, so emotions "
    "can be compared with each other."
)
chart = emotions.sort_values("ratio", ascending=False).head(12).copy()
chart["group"] = chart["emotion"].map(group_of)
chart["name"] = chart["emotion"].map(label)
names = chart["name"].tolist()
reach = max(1.6, chart["ratio"].max() * 1.08)
y = alt.Y("name:N", sort=names, title=None, axis=alt.Axis(labelColor=INK, labelFontSize=13))
bars = alt.Chart(chart).mark_bar(cornerRadiusEnd=4, height=15).encode(
    y=y,
    x=alt.X("ratio:Q", scale=alt.Scale(domain=[0, reach]), title="Strength (1.0 = detected)"),
    color=color("group", GROUP_ORDER, GROUP_COLORS, alt.Legend(title=None, orient="top")),
    tooltip=["emotion", "group", alt.Tooltip("ratio:Q", title="strength", format=".2f"),
             alt.Tooltip("score:Q", format=".2f"), alt.Tooltip("threshold:Q", title="detection line", format=".2f"),
             "detected"],
)
line = alt.Chart(pd.DataFrame({"x": [1.0]}))
show(
    (bars
     + line.mark_rule(color=INK, strokeDash=[4, 3]).encode(x="x:Q")
     + line.mark_text(text="detected →", align="left", dx=5, y=-6, color=INK, fontSize=11).encode(x="x:Q"))
    .properties(height=12 * 28)
)
with st.expander("All 28 emotions as a table"):
    table = emotions.assign(emotion=emotions["emotion"].map(label), group=emotions["emotion"].map(group_of))
    st.dataframe(
        table[["emotion", "group", "ratio", "score", "threshold", "detected"]]
        .rename(columns={"ratio": "strength", "threshold": "detection line"}),
        hide_index=True, width="stretch",
        column_config={"strength": st.column_config.NumberColumn(format="%.2f"),
                       "score": st.column_config.NumberColumn(format="%.3f"),
                       "detection line": st.column_config.NumberColumn(format="%.2f")},
    )

st.caption("mi-person learned from Reddit comments, so it reads short, informal English best. "
           "Sarcasm and very long texts are harder. See 🔬 **mi-model** for how accurate it is.")
