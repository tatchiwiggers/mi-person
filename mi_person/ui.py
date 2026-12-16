"""Shared look for the Streamlit pages: the original mi-person style, chart chrome and widgets."""

from __future__ import annotations

import html
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from mi_person.catalog import EMOJI, GROUP, SENTIMENT_EMOJI
from mi_person.predict import load_models

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"

# Brand colours from the original 2022 app (page chrome only: header, buttons, cards).
SNOW, SAGE, SUNFLOWER, RED_BRAND, CRIMSON = "#FFFAFA", "#73AB84", "#FFD400", "#F72C25", "#C60C35"
SAGE_LIGHT = "#C4D8C8"  # the label pills on the original emotion cards

# Chart colours: deeper steps of the same hues, validated against the snow surface.
# Red and green sit close for deuteranopes, so every mark also carries an emoji and a text label.
SURFACE = SNOW
INK = "#131111"
INK_2 = "#5f5858"
GRID = "#ece5e5"
AXIS = "#cfc6c6"
SENTIMENT_COLORS = {"negative": "#e0342c", "neutral": "#c99a00", "positive": "#3d8c57"}
GROUP_COLORS = SENTIMENT_COLORS | {"ambiguous": "#7b61c9"}
SENTIMENT_ORDER = ["negative", "neutral", "positive"]
GROUP_ORDER = ["positive", "negative", "ambiguous", "neutral"]

CSS = f"""
<style>
h1, h2, h3, button[data-baseweb="tab"] p {{
  font-family: "Gill Sans", "Gill Sans MT", Calibri, "Trebuchet MS", sans-serif;
}}
h1 {{ border-bottom: 1px solid {SAGE}; padding-bottom: .3rem; }}
header[data-testid="stHeader"] {{
  background-image: linear-gradient(to left, {SAGE}, {SUNFLOWER}, {RED_BRAND});
  height: .35rem;
}}
.stButton > button[kind="primary"], .stFormSubmitButton > button, .stDownloadButton > button[kind="primary"] {{
  background-color: {CRIMSON}; border-color: {CRIMSON}; color: #fff; font-size: 1.1rem;
}}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover,
.stDownloadButton > button[kind="primary"]:hover {{
  background-color: #920000; border-color: #920000; color: #fff;
}}
.mi-cards {{ display: flex; flex-wrap: wrap; gap: .75rem; margin: .5rem 0 1rem; }}
.mi-card {{
  background: #fff; border-radius: .6rem; padding: .9rem .6rem .7rem; width: 8.2rem;
  text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,.08);
}}
.mi-card .emoji {{ font-size: 2.4rem; line-height: 1.2; }}
.mi-card .name {{
  background: {SAGE_LIGHT}; border-radius: .4rem; margin-top: .5rem; padding: .2rem .3rem;
  font-family: ui-monospace, Menlo, monospace; letter-spacing: .08em; font-size: .78rem;
  text-transform: uppercase; color: {INK};
}}
.mi-card .note {{ color: {INK_2}; font-size: .78rem; margin-top: .35rem; }}
.mi-text {{
  background: #fff; border-radius: .6rem; padding: .9rem 1rem; line-height: 2;
  box-shadow: 0 1px 3px rgba(0,0,0,.08); font-size: 1.05rem;
}}
.mi-text mark {{ border-radius: .3rem; padding: .1rem .2rem; color: {INK}; }}
</style>
"""


def inject_css() -> None:
    st.html(CSS)


def show(chart: alt.TopLevelMixin) -> None:
    """Render an Altair chart with the light chart chrome (surface, hairline grid, recessive axes)."""
    st.altair_chart(
        chart.configure(background=SURFACE, font="Helvetica, Arial, sans-serif")
        .configure_view(stroke=None)
        .configure_axis(gridColor=GRID, domainColor=AXIS, tickColor=AXIS,
                        labelColor=INK_2, titleColor=INK_2, labelFontSize=12, titleFontSize=12)
        .configure_axisQuantitative(tickCount=5)
        .configure_legend(labelColor=INK_2, titleColor=INK_2, labelFontSize=12),
        width="stretch",
        theme=None,  # use exactly these colours, not Streamlit's chart theme
    )


def color(field: str, order: list[str], palette: dict[str, str], legend: alt.Legend | None = None) -> alt.Color:
    return alt.Color(f"{field}:N", scale=alt.Scale(domain=order, range=[palette[k] for k in order]),
                     legend=legend)


def sentiment_meter(shares: dict[str, float]) -> alt.LayerChart:
    """One 100% bar split into negative | neutral | positive, labelled with emoji and percentage."""
    df = pd.DataFrame({"sentiment": SENTIMENT_ORDER, "share": [shares.get(s, 0.0) for s in SENTIMENT_ORDER]})
    df["order"] = range(len(df))
    df["label"] = [f"{SENTIMENT_EMOJI[s]} {v:.0%}" if v >= 0.09 else "" for s, v in zip(df["sentiment"], df["share"])]
    base = alt.Chart(df).encode(
        x=alt.X("share:Q", stack="zero", axis=None, scale=alt.Scale(domain=[0, 1])),
        order="order:Q",
        tooltip=["sentiment", alt.Tooltip("share:Q", format=".1%")],
    )
    bar = base.mark_bar(height=34, stroke=SURFACE, strokeWidth=2, cornerRadius=4).encode(
        color=color("sentiment", SENTIMENT_ORDER, SENTIMENT_COLORS))
    text = base.mark_text(color="#ffffff", fontSize=14, fontWeight="bold").encode(
        x=alt.X("mid:Q"), text="label:N").transform_stack(
            stack="share", as_=["lo", "hi"], groupby=[], sort=[alt.SortField("order")]
        ).transform_calculate(mid="(datum.lo + datum.hi) / 2")
    return (bar + text).properties(height=44)


def emotion_cards(rows: list[dict]) -> None:
    """Cards in the style of the original app: big emoji, label pill, optional note."""
    cards = "".join(
        f'<div class="mi-card"><div class="emoji">{EMOJI[r["emotion"]]}</div>'
        f'<div class="name">{html.escape(r["emotion"])}</div>'
        + (f'<div class="note">{html.escape(r["note"])}</div>' if r.get("note") else "")
        + "</div>"
        for r in rows
    )
    st.html(f'<div class="mi-cards">{cards}</div>')


def highlighted_text(text: str, words: pd.DataFrame) -> None:
    """The text with each word tinted by how much it pushes toward positive (green) or negative (red)."""
    scale = max(words["push"].abs().max(), 0.5) if len(words) else 1.0
    pieces, cursor = [], 0
    for w in words.itertuples():
        pieces.append(html.escape(text[cursor:w.start]))
        alpha = min(abs(w.push) / scale, 1.0) * 0.55
        token = html.escape(text[w.start:w.end])
        if alpha < 0.06:
            pieces.append(token)
        else:
            rgb = "61,140,87" if w.push > 0 else "224,52,44"
            pieces.append(f'<mark style="background: rgba({rgb},{alpha:.2f})" '
                          f'title="push {w.push:+.2f}">{token}</mark>')
        cursor = w.end
    pieces.append(html.escape(text[cursor:]))
    st.html(f'<div class="mi-text">{"".join(pieces)}</div>')


def group_of(emotion: str) -> str:
    return GROUP[emotion]


@st.cache_resource(show_spinner="Loading models…")
def models():
    return load_models()


@st.cache_data
def metrics() -> dict:
    return json.loads((REPORTS_DIR / "metrics.json").read_text())
