import altair as alt
import pandas as pd
import streamlit as st

from mi_person.predict import predict_batch
from mi_person.ui import INK, SENTIMENT_ORDER, color_scale, models, show

MAX_ROWS = 5_000
TEMPLATE = pd.DataFrame({"text": [
    "Loved the service, the staff were so kind.",
    "My order arrived broken and nobody answers the phone.",
    "Delivery is scheduled for Monday.",
]})

st.title("Score a whole CSV")
st.write(
    f"Upload a CSV with one text per row (up to {MAX_ROWS:,} rows). You get back the same rows with a "
    "sentiment, the model's confidence and the detected emotions, ready to download."
)
st.download_button("Download a template CSV", TEMPLATE.to_csv(index=False), "mi-person-template.csv", "text/csv")

upload = st.file_uploader("CSV file", type="csv")
if upload is None:
    st.stop()

try:
    df = pd.read_csv(upload)
except Exception as exc:  # malformed uploads should explain themselves, not crash the page
    st.error(f"Could not read that file as CSV: {exc}")
    st.stop()

text_columns = [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]
if not text_columns:
    st.error("No text column found in that file.")
    st.stop()
column = st.selectbox("Which column holds the text?", text_columns,
                      index=text_columns.index("text") if "text" in text_columns else 0)

if len(df) > MAX_ROWS:
    st.warning(f"The file has {len(df):,} rows; scoring the first {MAX_ROWS:,}.")
    df = df.head(MAX_ROWS)

with st.spinner(f"Scoring {len(df):,} texts…"):
    scored = predict_batch(df[column], models()).drop(columns="text")
out = pd.concat([df.reset_index(drop=True), scored], axis=1)

counts = (out["sentiment"].value_counts().reindex(SENTIMENT_ORDER, fill_value=0)
          .rename_axis("sentiment").reset_index(name="texts"))
counts["share"] = counts["texts"] / counts["texts"].sum()
base = alt.Chart(counts).encode(
    y=alt.Y("sentiment:N", sort=SENTIMENT_ORDER, title=None, axis=alt.Axis(labelColor=INK, labelFontSize=13)),
    x=alt.X("texts:Q", title="Texts"),
    tooltip=["sentiment", "texts", alt.Tooltip("share:Q", format=".0%")],
)
st.subheader("Sentiment mix")
show((base.mark_bar(cornerRadiusEnd=4, height=22).encode(color=color_scale("sentiment"))
      + base.mark_text(align="left", dx=6, color=INK, fontSize=12).encode(text=alt.Text("share:Q", format=".0%")))
     .properties(height=120))

st.subheader("Results")
st.dataframe(out, hide_index=True, width="stretch")
st.download_button("Download results CSV", out.to_csv(index=False), "mi-person-results.csv", "text/csv",
                   type="primary")
