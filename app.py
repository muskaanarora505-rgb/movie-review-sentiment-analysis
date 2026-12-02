"""Streamlit app: movie review sentiment with calibrated confidence and word-level explanation.

Run locally:   streamlit run app.py
Deploy:        push this folder to GitHub -> share.streamlit.io -> New app -> app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from text_pipeline import TextPreprocessor, explain  # noqa: F401  (must be importable before loading)

st.set_page_config(page_title="Movie Review Sentiment", page_icon="🎬", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "models" / "movie_sentiment_pipeline.joblib")


model = load_model()


def confidence_label(p: float) -> str:
    c = max(p, 1 - p)
    if c >= 0.9:
        return "High"
    if c >= 0.7:
        return "Medium"
    return "Low – mixed or ambiguous review"


st.title("🎬 Movie Review Sentiment Predictor")
st.write("TF-IDF + linear classifier trained on 49,582 IMDB reviews, with negation handling "
         "and calibrated probabilities.")

tab_single, tab_batch = st.tabs(["Single review", "Batch (CSV)"])

with tab_single:
    examples = {
        "—": "",
        "Negation": "I didn't enjoy this movie at all.",
        "Mixed": "Not a great film, but the acting was not bad at all.",
        "Positive": "An absolute masterpiece, beautifully shot and wonderfully acted.",
    }
    choice = st.selectbox("Try an example", list(examples))
    review = st.text_area("Enter a movie review", value=examples[choice], height=160,
                          placeholder="Example: I absolutely loved this movie...")

    if st.button("Predict sentiment", type="primary"):
        if not review.strip():
            st.warning("Please enter a review.")
        else:
            p = float(model.predict_proba([review])[0, 1])
            label = "Positive 😊" if p >= 0.5 else "Negative 😞"
            c1, c2, c3 = st.columns(3)
            c1.metric("Prediction", label)
            c2.metric("Confidence", f"{max(p, 1 - p):.0%}")
            c3.metric("P(positive)", f"{p:.2f}")
            st.caption(f"Confidence level: **{confidence_label(p)}**")
            st.progress(p, text="negative ← → positive")

            why = explain(model, review, top_n=8)
            if len(why):
                st.subheader("Why? Words that drove the prediction")
                st.caption("Terms starting with `not_` were negated, e.g. `not_good` = 'not good'.")
                st.bar_chart(why.set_index("term")["contribution"], horizontal=True)

with tab_batch:
    st.write("Upload a CSV with a **review** column to score many reviews at once.")
    file = st.file_uploader("CSV file", type="csv")
    if file is not None:
        data = pd.read_csv(file)
        if "review" not in data.columns:
            st.error("The file needs a column named 'review'.")
        else:
            probs = model.predict_proba(data["review"].astype(str))[:, 1]
            data["predicted"] = ["positive" if p >= 0.5 else "negative" for p in probs]
            data["confidence"] = [round(max(p, 1 - p), 3) for p in probs]
            st.metric("Share positive", f"{(data.predicted == 'positive').mean():.0%}")
            st.dataframe(data.head(200), use_container_width=True)
            st.download_button("Download predictions", data.to_csv(index=False), "predictions.csv", "text/csv")
