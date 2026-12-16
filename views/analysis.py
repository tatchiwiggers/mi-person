import altair as alt
import pandas as pd
import streamlit as st

from mi_person.catalog import EMOJI, SENTIMENT_EMOJI, label
from mi_person.predict import predict_batch
from mi_person.ui import (GROUP_COLORS, GROUP_ORDER, INK, INK_2, ROOT, color, group_of, models,
                          sentiment_meter, show)

MAX_ROWS = 5_000
SAMPLE = ROOT / "assets" / "sample_reviews.csv"
TEMPLATE = pd.DataFrame({"text": [
    "Loved the service, the staff were so kind.",
    "My order arrived broken and nobody answers the phone.",
    "Delivery is scheduled for Monday.",
]})


@st.cache_data(show_spinner=False, max_entries=8)
def score(texts: tuple[str, ...]) -> pd.DataFrame:
    return predict_batch(list(texts), models()).drop(columns="text")


st.title("mi-analysis")
st.markdown("### read a whole dataset in one go")
st.write(
    f"Upload a CSV with one text per row (reviews, survey answers, support tickets… up to {MAX_ROWS:,} rows). "
    "mi-person scores every row, shows you the overall mood and which texts need a reply first, and "
    "gives you the results back as a CSV."
)

c1, c2 = st.columns(2)
c1.download_button("📄 Download a template CSV", TEMPLATE.to_csv(index=False), "mi-person-template.csv",
                   "text/csv", width="stretch")
if c2.button("✨ Try it with 30 sample reviews", width="stretch"):
    st.session_state.use_sample = True

upload = st.file_uploader("Your CSV file", type="csv")
if upload is not None:
    try:
        df = pd.read_csv(upload)
    except Exception as exc:  # malformed uploads should explain themselves, not crash the page
        st.error(f"Could not read that file as CSV: {exc}")
        st.stop()
    source = upload.name
elif st.session_state.get("use_sample"):
    df, source = pd.read_csv(SAMPLE), "30 sample reviews"
else:
    st.info("Upload a CSV, or click **Try it with 30 sample reviews** to see what you get.")
    st.stop()

text_columns = [c for c in df.columns if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object]
if not text_columns:
    st.error("No text column found in that file.")
    st.stop()
column = st.selectbox("Which column holds the text?", text_columns,
                      index=text_columns.index("text") if "text" in text_columns else 0)
if len(df) > MAX_ROWS:
    st.warning(f"The file has {len(df):,} rows; scoring the first {MAX_ROWS:,}.")
    df = df.head(MAX_ROWS)

with st.spinner(f"Scoring {len(df):,} texts…"):
    scored = score(tuple(df[column].fillna("").astype(str)))
out = pd.concat([df.reset_index(drop=True), scored], axis=1)
n = len(out)
shares = out["sentiment"].value_counts(normalize=True).to_dict()

# --- Overview -------------------------------------------------------------------------
st.divider()
st.subheader(f"The mood in {source}")
k = st.columns(4)
k[0].metric("Texts scored", f"{n:,}")
for col, s in zip(k[1:], ["positive", "neutral", "negative"]):
    col.metric(f"{SENTIMENT_EMOJI[s]} {s.capitalize()}", f"{shares.get(s, 0):.0%}",
               help=f"{int(round(shares.get(s, 0) * n)):,} texts")
show(sentiment_meter(shares))

# --- Emotions -------------------------------------------------------------------------
exploded = out.assign(emotion=out["emotions"].str.split(", ")).explode("emotion")
exploded = exploded[exploded["emotion"].fillna("") != ""]
counts = exploded["emotion"].value_counts().rename_axis("emotion").reset_index(name="texts").head(12)
st.subheader("Which emotions come up most")
if counts.empty:
    st.write("No emotion was detected in these texts.")
else:
    counts["share"] = counts["texts"] / n
    counts["group"] = counts["emotion"].map(group_of)
    counts["name"] = counts["emotion"].map(label)
    base = alt.Chart(counts).encode(
        y=alt.Y("name:N", sort=counts["name"].tolist(), title=None,
                axis=alt.Axis(labelColor=INK, labelFontSize=13)),
        x=alt.X("share:Q", title="Share of texts", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, counts["share"].max() * 1.18])),
        tooltip=["emotion", "group", "texts", alt.Tooltip("share:Q", format=".0%")],
    )
    show((base.mark_bar(cornerRadiusEnd=4, height=15)
          .encode(color=color("group", GROUP_ORDER, GROUP_COLORS, alt.Legend(title=None, orient="top")))
          + base.mark_text(align="left", dx=5, color=INK_2, fontSize=11).encode(text="texts:Q"))
         .properties(height=len(counts) * 28))
    st.caption("A text can show several emotions, so the shares add up to more than 100%.")

# --- Triage ---------------------------------------------------------------------------
urgent = out[out["sentiment"] == "negative"].sort_values("p_negative", ascending=False).head(5)
st.subheader("🚨 Reply to these first")
if urgent.empty:
    st.success("No negative texts here. 🎉")
else:
    st.caption("The texts mi-person is most sure are negative.")
    for r in urgent.itertuples():
        tags = " ".join(f"{EMOJI[e]} {e}" for e in str(r.emotions).split(", ") if e in EMOJI)
        st.error(f"“{out.loc[r.Index, column]}”  \n"
                 f"{r.p_negative:.0%} negative · {tags}", icon="🙁")

# --- Results --------------------------------------------------------------------------
st.subheader("All results")
f1, f2 = st.columns(2)
pick_sentiment = f1.multiselect("Sentiment", ["positive", "neutral", "negative"],
                                format_func=lambda s: f"{SENTIMENT_EMOJI[s]} {s}")
all_emotions = sorted(exploded["emotion"].unique())
pick_emotion = f2.multiselect("Emotion", all_emotions, format_func=label)
view = out
if pick_sentiment:
    view = view[view["sentiment"].isin(pick_sentiment)]
if pick_emotion:
    view = view[view["emotions"].str.split(", ").map(lambda es: bool(set(es) & set(pick_emotion)))]
display = view.assign(
    mood=view["sentiment"].map(lambda s: f"{SENTIMENT_EMOJI[s]} {s}"),
    emotions=view["emotions"].map(lambda es: " ".join(EMOJI[e] + " " + e for e in es.split(", ") if e in EMOJI)),
)
st.dataframe(
    display[[column, "mood", "sentiment_confidence", "emotions"]],
    hide_index=True, width="stretch",
    column_config={column: st.column_config.TextColumn("text", width="medium"),
                   "mood": st.column_config.TextColumn(width="small"),
                   "emotions": st.column_config.TextColumn(width="medium"),
                   "sentiment_confidence": st.column_config.ProgressColumn(
                       "confidence", min_value=0, max_value=1, format="percent")},
)
st.caption(f"Showing {len(view):,} of {n:,} texts.")
st.download_button("⬇️ Download all results as CSV", out.to_csv(index=False), "mi-person-results.csv",
                   "text/csv", type="primary")
