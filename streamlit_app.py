"""mi-person: say the right thing at the right time.

Run with `streamlit run streamlit_app.py`.
"""

import streamlit as st

from mi_person.ui import inject_css

st.set_page_config(page_title="mi-person", page_icon="💬", layout="centered")
inject_css()

page = st.navigation([
    st.Page("views/home.py", title="mi-person", icon="🏠", default=True),
    st.Page("views/analysis.py", title="mi-analysis", icon="🪄"),
    st.Page("views/project.py", title="mi-project", icon="📢"),
    st.Page("views/model.py", title="mi-model", icon="🔬"),
])

with st.sidebar:
    st.markdown("**say the right thing at the right time**")
    st.caption(
        "🏠 analyze one text · 🪄 score a whole CSV · 📢 meet the 28 emotions · 🔬 see how accurate it is"
    )
    st.divider()
    st.caption(
        "Originally a 4-person Le Wagon team project (2022) with Carlos Lima, Luiza Rosalba and "
        "Thaís Carreira; modernized and maintained by Tabatha Wiggers (2026)."
    )
    st.caption("[Source on GitHub](https://github.com/tatchiwiggers/mi-person)")

page.run()
