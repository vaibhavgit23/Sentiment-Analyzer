
import streamlit as st
from transformers import pipeline

st.set_page_config(
    page_title="Movie Review Sentiment Analyzer",
    page_icon="🎬"
)

@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )

sentiment_analyzer = load_model()

st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Enter a movie review to understand its sentiment.")

review = st.text_area(
    "Write your movie review:",
    placeholder="The movie was amazing..."
)

if st.button("Analyze Sentiment"):
    if review.strip():
        result = sentiment_analyzer(review)[0]

        label = result["label"]
        score = result["score"] * 100

        if label == "POSITIVE":
            st.success("Sentiment: POSITIVE 😊")
        else:
            st.error("Sentiment: NEGATIVE 😞")

        st.metric("Confidence", f"{score:.2f}%")
    else:
        st.warning("Please enter a review first.")
