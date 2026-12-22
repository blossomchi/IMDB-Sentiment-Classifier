"""
NeuroNLP: Semantic Text Intelligence & Sentiment Studio
Week 3 — Sentiment Analyzer Web App with Streamlit

Run from the project directory:
    streamlit run app.py

Expected model:
    model/sentiment_pipeline.joblib
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "sentiment_pipeline.joblib"

st.set_page_config(
    page_title="NeuroNLP Sentiment Studio",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 NeuroNLP: Sentiment Studio")
st.write(
    "Analyze one movie or product review, or upload a CSV file "
    "to analyze multiple reviews."
)


@st.cache_resource
def load_model():
    """Load the trained pipeline once and cache it."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Place sentiment_pipeline.joblib inside the model folder."
        )
    return joblib.load(MODEL_PATH)


try:
    pipeline = load_model()
except Exception as error:
    st.error(f"Could not load the sentiment model: {error}")
    st.info(
        "Check that model/sentiment_pipeline.joblib exists and that "
        "the packages in requirements.txt are installed."
    )
    st.stop()


def get_prediction(review_text):
    """Predict sentiment and return the predicted class probability."""
    prediction = pipeline.predict([review_text])[0]

    if not hasattr(pipeline, "predict_proba"):
        raise RuntimeError("The loaded model does not support probability estimates.")

    probabilities = pipeline.predict_proba([review_text])[0]
    probability_by_class = dict(zip(pipeline.classes_, probabilities))
    confidence = float(probability_by_class[prediction])

    return str(prediction), confidence, probability_by_class


def count_words(text):
    return len(str(text).strip().split())


single_tab, batch_tab = st.tabs(
    ["✍️ Single Review Analysis", "📁 Batch CSV Analysis"]
)

# ------------------------------------------------------------
# Single-review mode
# ------------------------------------------------------------
with single_tab:
    st.subheader("Analyze one review")
    review_text = st.text_area(
        "Enter a movie or product review:",
        height=180,
        placeholder="Example: The movie was excellent. The acting and story were wonderful.",
    )

    if st.button("Analyze Review", type="primary"):
        text_to_analyze = review_text.strip()

        if not text_to_analyze:
            st.warning("Please enter a review before clicking Analyze.")
        elif count_words(text_to_analyze) < 3:
            st.warning("Please enter at least 3 words.")
        else:
            try:
                label, confidence, probabilities = get_prediction(text_to_analyze)

                st.subheader("Prediction")
                if label.lower() == "positive":
                    st.success(f"😊 Sentiment: {label.capitalize()}")
                else:
                    st.error(f"☹️ Sentiment: {label.capitalize()}")

                st.metric("Prediction confidence", f"{confidence * 100:.2f}%")
                st.caption(
                    "This is the model's estimated probability for its prediction, "
                    "not a guarantee that the prediction is correct."
                )

                probability_df = pd.DataFrame(
                    {
                        "Sentiment": [str(key).capitalize() for key in probabilities],
                        "Probability": [float(value) for value in probabilities.values()],
                    }
                ).set_index("Sentiment")
                st.bar_chart(probability_df, use_container_width=True)

            except Exception as error:
                st.error(f"The review could not be analyzed: {error}")


# ------------------------------------------------------------
# Batch CSV mode
# ------------------------------------------------------------
with batch_tab:
    st.subheader("Analyze reviews from a CSV file")
    st.write(
        "Upload a CSV, select the column containing review text, "
        "and analyze every non-empty review."
    )

    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"],
        accept_multiple_files=False,
    )

    if uploaded_file is not None:
        if not uploaded_file.name.lower().endswith(".csv"):
            st.error("Invalid file type. Please upload a .csv file.")
        else:
            try:
                uploaded_file.seek(0)
                uploaded_df = pd.read_csv(uploaded_file)

                if uploaded_df.empty:
                    st.warning("The uploaded CSV contains no data rows.")
                elif len(uploaded_df.columns) == 0:
                    st.warning("The uploaded CSV does not contain any columns.")
                else:
                    st.success(
                        f"CSV uploaded: {len(uploaded_df)} rows and "
                        f"{len(uploaded_df.columns)} columns."
                    )

                    text_column = st.selectbox(
                        "Select the column containing review text:",
                        options=list(uploaded_df.columns),
                    )

                    if st.button("Analyze CSV Reviews", type="primary"):
                        results_df = uploaded_df.copy()
                        source_column = results_df[text_column]

                        valid_mask = (
                            source_column.notna()
                            & source_column.astype(str).str.strip().ne("")
                        )
                        blank_count = int((~valid_mask).sum())

                        if blank_count:
                            st.warning(
                                f"{blank_count} blank or missing row(s) "
                                "will be skipped."
                            )

                        results_df["predicted_sentiment"] = "Not analyzed"
                        results_df["confidence"] = pd.NA

                        valid_reviews = source_column[valid_mask].astype(str).tolist()

                        if not valid_reviews:
                            st.warning(
                                "No usable review text was found in that column. "
                                "Please choose another column or upload a different CSV."
                            )
                        else:
                            try:
                                predictions = pipeline.predict(valid_reviews)

                                if not hasattr(pipeline, "predict_proba"):
                                    raise RuntimeError(
                                        "The loaded model does not support probability estimates."
                                    )

                                probabilities = pipeline.predict_proba(valid_reviews)
                                confidence_scores = probabilities.max(axis=1)

                                results_df.loc[
                                    valid_mask, "predicted_sentiment"
                                ] = [str(value) for value in predictions]
                                results_df.loc[
                                    valid_mask, "confidence"
                                ] = confidence_scores

                                st.success(
                                    f"Successfully analyzed {len(valid_reviews)} review(s)."
                                )
                                st.subheader("Prediction results")
                                st.dataframe(
                                    results_df,
                                    use_container_width=True,
                                    hide_index=True,
                                )

                                sentiment_counts = (
                                    results_df.loc[valid_mask, "predicted_sentiment"]
                                    .value_counts()
                                    .reindex(["positive", "negative"], fill_value=0)
                                )
                                chart_df = pd.DataFrame(
                                    {
                                        "Sentiment": [
                                            label.capitalize()
                                            for label in sentiment_counts.index
                                        ],
                                        "Number of reviews": sentiment_counts.values,
                                    }
                                ).set_index("Sentiment")

                                st.subheader("Sentiment distribution")
                                st.bar_chart(chart_df, use_container_width=True)

                                csv_data = results_df.to_csv(index=False).encode("utf-8")
                                st.download_button(
                                    "⬇️ Download results as CSV",
                                    data=csv_data,
                                    file_name="neuronlp_sentiment_results.csv",
                                    mime="text/csv",
                                )

                            except Exception as error:
                                st.error(f"Could not analyze the reviews: {error}")

            except pd.errors.EmptyDataError:
                st.error(
                    "The uploaded CSV is empty. Please upload a CSV containing data."
                )
            except pd.errors.ParserError:
                st.error(
                    "This file is not a valid CSV or its formatting is incorrect."
                )
            except UnicodeDecodeError:
                st.error(
                    "Could not read the file encoding. Save it as UTF-8 CSV and try again."
                )
            except Exception as error:
                st.error(f"Unable to read the uploaded file: {error}")


st.divider()
st.caption("NeuroNLP | Week 3 Streamlit Sentiment Analyzer")
