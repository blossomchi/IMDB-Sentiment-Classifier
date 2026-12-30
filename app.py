"""
NeuroNLP: Semantic Text Intelligence & Sentiment Studio
Week 4 — Compare a Scikit-learn model with a Hugging Face transformer.

Run:
    streamlit run app.py

Expected project files:
    model/sentiment_pipeline.joblib
"""

from pathlib import Path
import time

import joblib
import pandas as pd
import streamlit as st
from transformers import pipeline as hf_pipeline

BASE_DIR = Path(__file__).resolve().parent
SKLEARN_MODEL_PATH = BASE_DIR / "model" / "sentiment_pipeline.joblib"
TRANSFORMER_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

st.set_page_config(
    page_title="NeuroNLP Sentiment Studio",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 NeuroNLP: Semantic Text Intelligence & Sentiment Studio")
st.write(
    "Explore sentiment analysis with two approaches: a model trained on IMDB "
    "reviews and a pre-trained Hugging Face transformer."
)

with st.expander("How it works", expanded=False):
    st.markdown(
        """
        - **My trained model:** a TF-IDF + Logistic Regression pipeline trained
          on the IMDB movie-review dataset.
        - **Pre-trained transformer:** DistilBERT fine-tuned on the SST-2
          sentiment dataset and loaded from Hugging Face.
        - **Compare models:** both models analyze the same review so you can
          inspect their predictions and confidence estimates side by side.
        - **Batch analysis:** upload a CSV and apply the trained IMDB model to
          the selected review-text column.

        Confidence is a model score/probability, not a guarantee of correctness.
        """
    )

@st.cache_resource
def load_sklearn_model():
    if not SKLEARN_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {SKLEARN_MODEL_PATH}. "
            "Place sentiment_pipeline.joblib inside the model folder."
        )
    return joblib.load(SKLEARN_MODEL_PATH)

@st.cache_resource
def load_transformer():
    # First run downloads the model. Subsequent app interactions reuse the cache.
    return hf_pipeline(
        task="sentiment-analysis",
        model=TRANSFORMER_NAME,
        tokenizer=TRANSFORMER_NAME,
        device=-1,
    )

try:
    sklearn_model = load_sklearn_model()
except Exception as error:
    st.error(f"Could not load the trained IMDB model: {error}")
    st.info("Check model/sentiment_pipeline.joblib and your installed packages.")
    st.stop()

def sklearn_prediction(text):
    label = str(sklearn_model.predict([text])[0]).lower()
    confidence = None
    if hasattr(sklearn_model, "predict_proba"):
        probabilities = sklearn_model.predict_proba([text])[0]
        class_probabilities = dict(zip(sklearn_model.classes_, probabilities))
        confidence = float(class_probabilities.get(label, max(probabilities)))
    return label, confidence

def transformer_prediction(text):
    # truncation=True protects the transformer from over-length input.
    result = load_transformer()(text, truncation=True, max_length=512)[0]
    return str(result["label"]).lower(), float(result["score"])

def show_prediction(column, model_name, label, confidence):
    column.subheader(model_name)
    if label in ("positive", "pos", "label_1"):
        column.success("😊 Positive")
    else:
        column.error("☹️ Negative")
    if confidence is not None:
        column.metric("Confidence / model score", f"{confidence * 100:.2f}%")

EXAMPLES = {
    "Positive example": (
        "This movie was wonderful. The performances were excellent, "
        "the story was engaging, and I enjoyed every minute."
    ),
    "Negative example": (
        "This film was boring and disappointing. The acting was weak, "
        "the story was confusing, and I regret watching it."
    ),
    "Mixed example": (
        "The acting was excellent, but the story was predictable "
        "and the ending was disappointing."
    ),
}

single_tab, compare_tab, batch_tab = st.tabs(
    ["✍️ Single Review", "⚖️ Compare Models", "📁 Batch CSV"]
)

with single_tab:
    st.subheader("Analyze one review with your trained model")
    selected_example = st.selectbox("Choose an example (optional)", ["Choose an example"] + list(EXAMPLES))
    if st.button("Load example", key="load_single_example"):
        if selected_example != "Choose an example":
            st.session_state["single_review_text"] = EXAMPLES[selected_example]
    review_text = st.text_area(
        "Enter a movie or product review:",
        height=160,
        key="single_review_text",
        placeholder="Type or paste a review here...",
    )
    if st.button("Analyze with my model", type="primary"):
        text = review_text.strip()
        if not text:
            st.warning("Please enter a review.")
        elif len(text.split()) < 3:
            st.warning("Please enter at least 3 words.")
        else:
            try:
                label, confidence = sklearn_prediction(text)
                show_prediction(st, "Your trained IMDB model", label, confidence)
            except Exception as error:
                st.error(f"Could not analyze this review: {error}")

with compare_tab:
    st.subheader("Compare both models on the same review")
    st.caption(
        "The first model was trained for this project. The second is a "
        "pre-trained transformer from Hugging Face."
    )
    selected_compare_example = st.selectbox(
        "Choose a clickable example",
        ["Choose an example"] + list(EXAMPLES),
        key="compare_example_choice",
    )
    if st.button("Load comparison example", key="load_compare_example"):
        if selected_compare_example != "Choose an example":
            st.session_state["compare_review_text"] = EXAMPLES[selected_compare_example]
    compare_text = st.text_area(
        "Review to compare:",
        height=170,
        key="compare_review_text",
        placeholder="Enter the same review for both models...",
    )
    if st.button("Compare models", type="primary"):
        text = compare_text.strip()
        if not text:
            st.warning("Please enter a review.")
        elif len(text.split()) < 3:
            st.warning("Please enter at least 3 words.")
        else:
            try:
                with st.spinner("Running both sentiment models..."):
                    left_label, left_conf = sklearn_prediction(text)
                    right_label, right_conf = transformer_prediction(text)
                left, right = st.columns(2)
                show_prediction(left, "My TF-IDF + Logistic Regression model", left_label, left_conf)
                show_prediction(right, "Hugging Face DistilBERT", right_label, right_conf)
                if left_label == right_label:
                    st.success("Both models predicted the same sentiment.")
                else:
                    st.warning("The models disagreed. Review the text and scores carefully.")
            except Exception as error:
                st.error(f"Model comparison failed: {error}")
                st.info(
                    "The transformer downloads on first use. Check your internet "
                    "connection and confirm transformers and torch are installed."
                )

with batch_tab:
    st.subheader("Analyze multiple reviews from a CSV")
    st.write("Upload a CSV, select the column containing review text, and analyze its non-empty rows.")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"], key="week4_csv")
    if uploaded_file is not None:
        try:
            uploaded_file.seek(0)
            uploaded_df = pd.read_csv(uploaded_file)
            if uploaded_df.empty or len(uploaded_df.columns) == 0:
                st.warning("The uploaded CSV contains no data rows or columns.")
            else:
                st.success(f"CSV uploaded: {len(uploaded_df)} rows and {len(uploaded_df.columns)} columns.")
                text_column = st.selectbox(
                    "Select the review-text column:",
                    options=list(uploaded_df.columns),
                    key="week4_text_column",
                )
                if st.button("Analyze CSV reviews", type="primary"):
                    results_df = uploaded_df.copy()
                    source = results_df[text_column]
                    valid_mask = source.notna() & source.astype(str).str.strip().ne("")
                    blank_count = int((~valid_mask).sum())
                    if blank_count:
                        st.warning(f"{blank_count} blank or missing row(s) will be skipped.")
                    results_df["predicted_sentiment"] = "Not analyzed"
                    results_df["confidence"] = pd.NA
                    valid_reviews = source[valid_mask].astype(str).tolist()
                    if not valid_reviews:
                        st.warning("No usable review text was found in the selected column.")
                    else:
                        predictions = sklearn_model.predict(valid_reviews)
                        results_df.loc[valid_mask, "predicted_sentiment"] = [str(x) for x in predictions]
                        if hasattr(sklearn_model, "predict_proba"):
                            probabilities = sklearn_model.predict_proba(valid_reviews)
                            results_df.loc[valid_mask, "confidence"] = probabilities.max(axis=1)
                        st.success(f"Successfully analyzed {len(valid_reviews)} review(s).")
                        st.dataframe(results_df, use_container_width=True, hide_index=True)
                        counts = results_df.loc[valid_mask, "predicted_sentiment"].value_counts()
                        st.subheader("Sentiment distribution")
                        st.bar_chart(counts)
                        st.download_button(
                            "⬇️ Download results as CSV",
                            data=results_df.to_csv(index=False).encode("utf-8"),
                            file_name="neuronlp_sentiment_results.csv",
                            mime="text/csv",
                        )
        except pd.errors.EmptyDataError:
            st.error("The uploaded CSV is empty. Please upload a CSV containing data.")
        except pd.errors.ParserError:
            st.error("The file is not a valid CSV or its formatting is incorrect.")
        except UnicodeDecodeError:
            st.error("Could not read the file encoding. Save it as UTF-8 CSV and try again.")
        except Exception as error:
            st.error(f"Unable to process the CSV: {error}")

st.divider()
st.caption("NeuroNLP | Week 4 — Transformer comparison")
