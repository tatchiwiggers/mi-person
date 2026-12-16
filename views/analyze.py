import altair as alt
import pandas as pd
import streamlit as st

from mi_person.predict import analyze
from mi_person.ui import BLUE, GRAY, INK, SENTIMENT_ORDER, color_scale, models, show

EXAMPLES = {
    "Grateful": "Thank you so much for helping me move, I honestly couldn't have done it without you!",
    "Annoyed": "Third time this week the bus didn't show up. I'm so done with this.",
    "Surprised": "Wait, she actually said yes?? I did not see that coming at all.",
    "Worried": "I haven't heard back from the doctor yet and I'm getting really nervous.",
    "Neutral": "The meeting has been moved to Thursday at 10am in room 4.",
}

st.title("What does this text feel like?")
st.write(
    "Type or paste a short English text (a comment, a review, a message). The models say whether "
    "it reads as positive, negative or neutral, and which of 27 emotions it expresses."
)

if "text" not in st.session_state:
    st.session_state.text = EXAMPLES["Grateful"]

choice = st.pills("Try an example", list(EXAMPLES), selection_mode="single")
if choice and st.session_state.get("last_example") != choice:
    st.session_state.text = EXAMPLES[choice]
st.session_state.last_example = choice

text = st.text_area("Text", key="text", height=110, max_chars=1000)
if not text.strip():
    st.info("Type some text to analyze.")
    st.stop()

result = analyze(text, models())
probs = result["sentiment_probabilities"]

# --- Sentiment ------------------------------------------------------------------------
st.subheader(f"Sentiment: {result['sentiment']}")
st.caption(f"The model is {probs[result['sentiment']]:.0%} confident.")

sentiment = pd.DataFrame({"sentiment": SENTIMENT_ORDER, "probability": [probs[s] for s in SENTIMENT_ORDER]})
base = alt.Chart(sentiment).encode(
    y=alt.Y("sentiment:N", sort=SENTIMENT_ORDER, title=None, axis=alt.Axis(labelColor=INK, labelFontSize=13)),
    x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", tickCount=5),
            title="Probability"),
    tooltip=["sentiment", alt.Tooltip("probability:Q", format=".1%")],
)
show(
    (base.mark_bar(cornerRadiusEnd=4, height=22).encode(color=color_scale("sentiment"))
     + base.mark_text(align="left", dx=6, color=INK, fontSize=12).encode(text=alt.Text("probability:Q", format=".0%")))
    .properties(height=120)
)

# --- Emotions -------------------------------------------------------------------------
emotions = result["emotions"]
detected = emotions.loc[emotions["detected"], "emotion"].tolist()
st.subheader("Emotions: " + (", ".join(detected) if detected else "none detected"))
st.caption(
    "Each emotion has its own classifier and its own cut-off (the white tick), tuned on held-out data. "
    "An emotion counts as detected when its bar reaches the tick. Scores are not probabilities, so "
    "compare each bar with its own tick, not with the other bars."
)

top = emotions.head(8).copy()
top["status"] = top["detected"].map({True: "detected", False: "not detected"})
order = top["emotion"].tolist()
y = alt.Y("emotion:N", sort=order, title=None, axis=alt.Axis(labelColor=INK, labelFontSize=13))
bars = alt.Chart(top).mark_bar(cornerRadiusEnd=4, height=16).encode(
    y=y,
    x=alt.X("score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
    color=alt.Color("status:N", scale=alt.Scale(domain=["detected", "not detected"], range=[BLUE, GRAY]),
                    legend=alt.Legend(title=None, orient="top")),
    tooltip=["emotion", alt.Tooltip("score:Q", format=".2f"), alt.Tooltip("threshold:Q", title="cut-off", format=".2f"),
             "status"],
)
ticks = alt.Chart(top).mark_tick(color=INK, thickness=2, size=24).encode(
    y=y, x="threshold:Q",
    tooltip=["emotion", alt.Tooltip("threshold:Q", title="cut-off", format=".2f")],
)
show((bars + ticks).properties(height=8 * 30))
st.caption("Showing the 8 emotions closest to (or furthest past) their cut-off.")

with st.expander("All 28 scores as a table"):
    st.dataframe(
        emotions[["emotion", "score", "threshold", "detected"]].rename(columns={"threshold": "cut-off"}),
        hide_index=True, width="stretch",
        column_config={"score": st.column_config.NumberColumn(format="%.3f"),
                       "cut-off": st.column_config.NumberColumn(format="%.2f")},
    )

st.caption(
    "Trained on Reddit comments (GoEmotions). Works best on short, informal English; sarcasm and "
    "long texts are harder. See **How it works** for the accuracy numbers."
)
