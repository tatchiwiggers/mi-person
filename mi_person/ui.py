"""Shared look for the Streamlit pages: colours, chart chrome and cached loaders."""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import streamlit as st

from mi_person.predict import load_models

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"

# Dark palette, validated against the #191919 surface.
SURFACE = "#191919"
INK = "#efefef"
INK_2 = "#9c9c9c"
BLUE = "#338ced"
RED = "#eb6263"
GRAY = "#6e6e6e"  # neutral midpoint: always shown with its name in text
SENTIMENT_COLORS = {"negative": RED, "neutral": GRAY, "positive": BLUE}
SENTIMENT_ORDER = ["negative", "neutral", "positive"]
HEAT_LOW, HEAT_HIGH = "#0e3d7e", "#cce3fd"  # blue ramp, dark to light, for the heatmap


def color_scale(field: str) -> alt.Color:
    return alt.Color(
        f"{field}:N",
        scale=alt.Scale(domain=SENTIMENT_ORDER, range=[SENTIMENT_COLORS[s] for s in SENTIMENT_ORDER]),
        legend=None,
    )


def show(chart: alt.TopLevelMixin) -> None:
    """Render an Altair chart with the dark chart chrome (surface, hairline grid, recessive axes)."""
    st.altair_chart(
        chart.configure(background=SURFACE)
        .configure_view(stroke=None)
        .configure_axis(gridColor="#303030", domainColor="#474747", tickColor="#474747",
                        labelColor=INK_2, titleColor=INK_2, labelFontSize=12, titleFontSize=12)
        .configure_axisQuantitative(tickCount=5)
        .configure_legend(labelColor=INK_2, titleColor=INK_2, labelFontSize=12),
        width="stretch",
        theme=None,  # use exactly these colours, not Streamlit's chart theme
    )


@st.cache_resource(show_spinner="Loading models…")
def models():
    return load_models()


@st.cache_data
def metrics() -> dict:
    return json.loads((REPORTS_DIR / "metrics.json").read_text())
