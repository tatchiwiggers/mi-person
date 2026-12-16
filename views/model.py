import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from mi_person.catalog import label
from mi_person.ui import (GROUP_COLORS, GROUP_ORDER, INK, INK_2, SENTIMENT_ORDER, SURFACE, color, group_of,
                          metrics, show)

MODEL, VADER = "#2b6cb0", "#9a9393"  # this model (blue) vs the baseline (gray)
HEAT_LOW, HEAT_HIGH = "#eaf2fd", "#0e3d7e"

m = metrics()
sent, emo = m["sentiment"], m["emotions"]
ci = sent["bootstrap_95ci"]
rows = m["dataset"]["rows"]

st.title("mi-model")
st.markdown("### how accurate is mi-person?")
st.write(
    f"""
Both models learn from **GoEmotions**, {sum(rows.values()):,} Reddit comments that people labelled with
27 emotions (or *neutral*). The dataset ships with fixed splits: {rows['train']:,} comments to train on,
{rows['validation']:,} to tune settings on, and {rows['test']:,} kept aside and scored only once, at the end.
Every number on this page comes from that untouched test set.

- **Sentiment.** The emotions are grouped into positive, negative and neutral using the dataset authors'
  own grouping. Comments that mix positive and negative emotions (about 1 in 9) are left out, because
  they have no single right answer.
- **Emotions.** One classifier per emotion, so a comment can have several. Each classifier's cut-off is
  tuned on the validation split to balance precision and recall for that emotion.
- **Model.** Word and word-pair frequencies (TF-IDF) fed to logistic regression. It is small, fast,
  runs on a CPU and is easy to inspect.
"""
)

# --- Sentiment vs VADER ---------------------------------------------------------------
st.header("Sentiment: better than the standard off-the-shelf tool")
diff = ci["difference_macro_f1"]
st.write(
    f"""
The usual quick tool for sentiment is **VADER**, a hand-built word list. On the same test comments the model
scores a macro F1 of **{sent['test']['macro_f1']:.2f}** against VADER's **{sent['vader_test']['macro_f1']:.2f}**.
Macro F1 is the average F1 of the three classes, so neutral counts as much as positive.

To check that the gap isn't luck, the test set was resampled 1,000 times and both tools scored on
each resample. The model wins by **{diff[0]:.3f} to {diff[1]:.3f}** (95% interval), so the gap is real.
"""
)
compare = pd.DataFrame({
    "tool": ["This model", "VADER"],
    "macro_f1": [sent["test"]["macro_f1"], sent["vader_test"]["macro_f1"]],
    "low": [ci["model_macro_f1"][0], ci["vader_macro_f1"][0]],
    "high": [ci["model_macro_f1"][1], ci["vader_macro_f1"][1]],
})
tool_color = alt.Color("tool:N", scale=alt.Scale(domain=["This model", "VADER"], range=[MODEL, VADER]), legend=None)
y = alt.Y("tool:N", title=None, sort=["This model", "VADER"], axis=alt.Axis(labelColor=INK, labelFontSize=13))
x_scale = alt.Scale(domain=[0.55, 0.75])
tooltip = ["tool", alt.Tooltip("macro_f1:Q", title="macro F1", format=".3f"),
           alt.Tooltip("low:Q", title="95% low", format=".3f"), alt.Tooltip("high:Q", title="95% high", format=".3f")]
show(
    (
        alt.Chart(compare).mark_rule(strokeWidth=2).encode(
            y=y, x=alt.X("low:Q", scale=x_scale, title="Macro F1 on the test set (95% interval)"),
            x2="high:Q", color=tool_color, tooltip=tooltip)
        + alt.Chart(compare).mark_point(filled=True, size=140, opacity=1, stroke=SURFACE, strokeWidth=2).encode(
            y=y, x=alt.X("macro_f1:Q", scale=x_scale), color=tool_color, tooltip=tooltip)
        + alt.Chart(compare).mark_text(dy=-14, color=INK, fontSize=12).encode(
            y=y, x=alt.X("macro_f1:Q", scale=x_scale), text=alt.Text("macro_f1:Q", format=".2f"))
    ).properties(height=130)
)

per_class = pd.DataFrame([
    {"sentiment": c, "tool": tool, "f1": report["per_class"][c]["f1"],
     "precision": report["per_class"][c]["precision"], "recall": report["per_class"][c]["recall"]}
    for tool, report in (("This model", sent["test"]), ("VADER", sent["vader_test"]))
    for c in SENTIMENT_ORDER
])
st.write(
    "The biggest difference is on **neutral** comments: VADER finds emotional words almost everywhere and "
    "recognises only about 4 in 10 neutral comments as neutral."
)
show(
    alt.Chart(per_class).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("sentiment:N", sort=SENTIMENT_ORDER, title=None, axis=alt.Axis(labelColor=INK, labelFontSize=13)),
        yOffset=alt.YOffset("tool:N", sort=["This model", "VADER"]),
        x=alt.X("f1:Q", scale=alt.Scale(domain=[0, 1]), title="F1 on the test set"),
        color=alt.Color("tool:N", scale=alt.Scale(domain=["This model", "VADER"], range=[MODEL, VADER]),
                        legend=alt.Legend(title=None, orient="top")),
        stroke=alt.value(SURFACE), strokeWidth=alt.value(2),  # 2px gap between neighbouring bars
        tooltip=["sentiment", "tool", alt.Tooltip("f1:Q", format=".3f"),
                 alt.Tooltip("precision:Q", format=".3f"), alt.Tooltip("recall:Q", format=".3f")],
    ).properties(height=220)
)
with st.expander("Per-class numbers as a table"):
    st.dataframe(per_class, hide_index=True, width="stretch")

# --- Confusion matrix -----------------------------------------------------------------
st.subheader("Where the model goes wrong")
cm = np.array(sent["test"]["confusion_matrix"])
cells = pd.DataFrame([
    {"true": t, "predicted": p, "comments": int(cm[i, j]), "share": cm[i, j] / cm[i].sum()}
    for i, t in enumerate(SENTIMENT_ORDER) for j, p in enumerate(SENTIMENT_ORDER)
])
st.write(
    "Each row is what the comment really was; each column is what the model said. Most mistakes involve "
    "*neutral*: mild comments are hard to separate from no emotion at all. Positive and negative are rarely "
    "swapped for each other."
)
axis = dict(labelColor=INK, labelFontSize=13, labelAngle=0)
heat = alt.Chart(cells).encode(
    x=alt.X("predicted:N", sort=SENTIMENT_ORDER, title="Model said", axis=alt.Axis(orient="top", **axis)),
    y=alt.Y("true:N", sort=SENTIMENT_ORDER, title="Really was", axis=alt.Axis(**axis)),
    tooltip=["true", "predicted", "comments", alt.Tooltip("share:Q", title="share of row", format=".0%")],
)
show(
    (
        heat.mark_rect(stroke=SURFACE, strokeWidth=2, cornerRadius=4).encode(
            color=alt.Color("share:Q", scale=alt.Scale(domain=[0, 1], range=[HEAT_LOW, HEAT_HIGH]),
                            legend=alt.Legend(title="Share of row", format="%")))
        + heat.mark_text(fontSize=13).encode(
            text=alt.Text("share:Q", format=".0%"),
            color=alt.condition("datum.share > 0.5", alt.value(SURFACE), alt.value(INK)))
    ).properties(height=260)
)

# --- Emotions -------------------------------------------------------------------------
st.header("Emotions: on par with the published BERT baseline")
e_ci = emo["test"]["macro_f1_bootstrap_95ci"]
ref = emo["reference"]
c1, c2 = st.columns(2)
c1.metric("This model, macro F1", f"{emo['test']['macro_f1']:.2f}", help="Average F1 over the 28 labels")
c1.caption(f"95% interval {e_ci[0]:.2f} to {e_ci[1]:.2f}")
c2.metric("Fine-tuned BERT, macro F1", f"{ref['test_macro_f1']:.2f}")
c2.caption("Reported in the GoEmotions paper (Demszky et al., 2020)")
st.write(
    "Picking out 28 labels is much harder than 3 sentiments. The paper's BERT model lands inside this model's "
    "95% interval, so the two are statistically indistinguishable on average. This model is far smaller and "
    "runs without a GPU, but it got there by tuning one cut-off per emotion (the paper used one shared cut-off), "
    "so this compares the two systems, not the two architectures."
)

per_emotion = (pd.DataFrame(emo["test"]["per_emotion"]).T.rename_axis("emotion").reset_index()
               .sort_values("f1", ascending=False))
per_emotion["support"] = per_emotion["support"].astype(int)
per_emotion["group"] = per_emotion["emotion"].map(group_of)
per_emotion["name"] = per_emotion["emotion"].map(label)
st.write(
    "Emotions with clear words do well (*gratitude*, *amusement*, *love*). The weakest are rare ones with "
    "few examples to learn from (*relief*, *nervousness*) and vague ones that overlap with their neighbours "
    "(*disappointment*, *caring*, *approval*, *annoyance*). Some emotions have very few test comments "
    "(*grief* has 6), so their scores are noisy: hover a bar to see how many."
)
order = per_emotion["name"].tolist()
avg = emo["test"]["macro_f1"]
show(
    (
        alt.Chart(per_emotion).mark_bar(cornerRadiusEnd=4, height=12).encode(
            y=alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelColor=INK, labelFontSize=12)),
            color=color("group", GROUP_ORDER, GROUP_COLORS, alt.Legend(title=None, orient="top")),
            x=alt.X("f1:Q", scale=alt.Scale(domain=[0, 1]), title="F1 on the test set"),
            tooltip=["emotion", "group", alt.Tooltip("f1:Q", format=".3f"), alt.Tooltip("precision:Q", format=".3f"),
                     alt.Tooltip("recall:Q", format=".3f"), alt.Tooltip("support:Q", title="test comments"),
                     alt.Tooltip("threshold:Q", title="cut-off", format=".2f")],
        )
        + alt.Chart(pd.DataFrame({"x": [avg]})).mark_rule(color=INK_2, strokeDash=[4, 3]).encode(x="x:Q")
        # Label the rule on the weakest emotion's row, where the bar stops well short of it.
        + alt.Chart(pd.DataFrame({"x": [avg], "name": [order[-1]], "label": [f"average {avg:.2f}"]}))
        .mark_text(align="left", dx=6, color=INK_2, fontSize=12)
        .encode(x="x:Q", y=alt.Y("name:N", sort=order), text="label:N")
    ).properties(height=28 * 23)
)
with st.expander("Per-emotion numbers as a table"):
    st.dataframe(per_emotion.drop(columns="name"), hide_index=True, width="stretch")

st.header("Limits")
st.write(
    """
- Trained on Reddit comments from 2005–2019, in English. Other kinds of text (formal email, product
  reviews, other languages) will score worse.
- A bag-of-words model can't follow sarcasm or negation over long distances (*"not what I'd call great"*).
- Labels come from crowd raters who often disagreed; some "mistakes" are cases where people would too.
"""
)
