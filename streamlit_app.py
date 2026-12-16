"""mi-person: sentiment and emotion detection for short English texts.

Run with `streamlit run streamlit_app.py`.
"""

import streamlit as st

st.set_page_config(page_title="mi-person · emotion detection", page_icon="💬", layout="centered")

page = st.navigation([
    st.Page("views/analyze.py", title="Analyze a text", icon="💬", default=True),
    st.Page("views/batch.py", title="Batch CSV", icon="📄"),
    st.Page("views/how_it_works.py", title="How it works", icon="📊"),
])

with st.sidebar:
    st.caption(
        "Originally a 4-person Le Wagon team project (2022) with Carlos Lima, Luiza Rosalba and "
        "Thaís Carreira; modernized and maintained by Tabatha Wiggers (2026)."
    )
    st.caption("[Source on GitHub](https://github.com/tatchiwiggers/mi-person)")

page.run()
