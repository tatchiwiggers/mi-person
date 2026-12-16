import streamlit as st

from mi_person.catalog import EMOJI, TIP
from mi_person.labels import SENTIMENT_GROUPS
from mi_person.ui import emotion_cards, metrics

st.title("mi-project")
st.markdown("### it's hard to communicate")
st.write(
    """
How do you know what the other person really means? Do you fully understand them? Is your message
getting across, judging by their reply?

**mi-person** was created to help people read the feelings behind a text, where the real meaning is
easy to miss because there is no context and no tone of voice. It works on anything from casual
messages to tweets, reviews, emails and conversations with chatbots, and it can read a whole dataset
in one go, so you can understand thousands of texts at once.

It sorts each text into three sentiments, **🙂 positive**, **😐 neutral** and **🙁 negative**, and spots
27 finer emotions underneath. Here they are:
"""
)

m = metrics()
per_emotion = m["emotions"]["test"]["per_emotion"]
test_rows = m["dataset"]["rows"]["test"]


def cards(names: list[str]) -> None:
    rows = sorted(names, key=lambda e: -per_emotion[e]["support"])
    emotion_cards([{"emotion": e, "note": f"in {per_emotion[e]['support'] / test_rows:.1%} of comments"}
                   for e in rows])


tabs = st.tabs(["🙂 POSITIVE", "🙁 NEGATIVE", "🤔 AMBIGUOUS", "😐 NEUTRAL"])
blurbs = {
    "positive": "Good feelings. A text with these (and no negative ones) reads as positive.",
    "negative": "Bad feelings. A text with these (and no positive ones) reads as negative.",
    "ambiguous": "These can go either way: a surprise can be lovely or awful. They don't decide the "
                 "sentiment on their own.",
}
for tab, group in zip(tabs, ["positive", "negative", "ambiguous"]):
    with tab:
        st.caption(blurbs[group])
        cards(SENTIMENT_GROUPS[group])
        with st.expander("How to reply to each"):
            for e in sorted(SENTIMENT_GROUPS[group], key=lambda e: -per_emotion[e]["support"]):
                st.markdown(f"{EMOJI[e]} **{e}**: {TIP[e]}")
with tabs[3]:
    st.caption("No particular emotion: plain, factual text.")
    cards(["neutral"])
    st.markdown(f"{EMOJI['neutral']} **neutral**: {TIP['neutral']}")

st.caption("Percentages show how often each emotion appears in the GoEmotions test comments.")

st.subheader("How it works, in three steps")
c1, c2, c3 = st.columns(3)
c1.markdown("**1. ✍️ You paste a text**  \nA message, a review, a tweet… or a whole CSV of them.")
c2.markdown("**2. 🧠 mi-person reads it**  \nModels trained on 54,000 human-labelled Reddit comments "
            "weigh every word and word pair.")
c3.markdown("**3. 💬 You get the answer**  \nThe sentiment, the emotions, the words that gave it away "
            "and a tip on how to reply.")

st.page_link("views/home.py", label="Try it now", icon="🏠")
st.page_link("views/model.py", label="See how accurate it is", icon="🔬")
st.markdown("Check out the code: [mi-person on GitHub](https://github.com/tatchiwiggers/mi-person)")
