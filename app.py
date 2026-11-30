"""
Movie Sentiment Predictor - Streamlit front end

Pipeline (same order the model was trained with):
    review text -> text cleaning (<br /> tags & whitespace)
                -> TfidfVectorizer ("tfidf")
                -> KNeighborsClassifier ("model") -> sentiment label

Run:
    pip install -r requirements.txt
    streamlit run app.py

Keep movie_sentiment_model.pkl in the same folder as this file.
"""

import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "movie_sentiment_model.pkl"


@st.cache_resource
def load_artifacts():
    art = joblib.load(MODEL_PATH)  # file was saved with joblib
    return art["model"], art["tfidf"]


def clean_text(text: str) -> str:
    """Clean HTML line breaks and extra whitespace before vectorization."""
    cleaned = re.sub(r"<br\s*/?>", " ", str(text), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()


def preprocess(review: str, tfidf):
    """Transform a cleaned review into the TF-IDF feature matrix the model expects."""
    cleaned = clean_text(review)
    return cleaned, tfidf.transform([cleaned])


# ----- UI -----
st.set_page_config(page_title="Movie Sentiment Predictor", page_icon="🎬", layout="centered")
st.title("🎬 Movie Sentiment Predictor")
st.write("Enter a movie review and click **Predict**.")

if not MODEL_PATH.exists():
    st.error(f"`{MODEL_PATH.name}` not found. Place it in the same folder as app.py.")
    st.stop()

model, tfidf = load_artifacts()

with st.form("sentiment_form"):
    st.subheader("Review details")
    review = st.text_area(
        "Movie review",
        value="A gripping story with great performances and solid pacing.",
        height=140,
    )
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    if not review.strip():
        st.warning("Please enter a movie review before predicting.")
        st.stop()

    cleaned_review, X = preprocess(review, tfidf)
    pred = model.predict(X)[0]
    label = str(pred).strip().capitalize()

    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        confidence = float(proba[list(model.classes_).index(pred)])

    st.divider()
    if label.lower() in {"positive", "pos", "1"}:
        st.success("✅ Positive Sentiment")
    else:
        st.error("❌ Negative Sentiment")

    if confidence is not None:
        c1, c2 = st.columns(2)
        c1.metric("Prediction", label)
        c2.metric("Confidence", f"{confidence:.0%}")
    else:
        st.metric("Prediction", label)

    with st.expander("Processed text & TF-IDF summary sent to the model"):
        non_zero = int(X.nnz)
        st.write(f"**Cleaned text:** {cleaned_review}")
        st.dataframe(
            pd.DataFrame(
                {
                    "metric": ["tfidf_features_total", "active_non_zero_terms"],
                    "value": [X.shape[1], non_zero],
                }
            ),
            hide_index=True,
        )