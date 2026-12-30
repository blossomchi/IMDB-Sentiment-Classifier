"""
Week 4 benchmark: compare the saved Week 2 scikit-learn pipeline with
Hugging Face DistilBERT on the same 300 reviews from the held-out test set.

Run from the project root:
    python benchmark_week4.py

Required:
    IMDB Dataset.csv
    model/sentiment_pipeline.joblib
"""

from pathlib import Path
import time

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from transformers import pipeline as hf_pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "IMDB Dataset.csv"
SKLEARN_PATH = ROOT / "model" / "sentiment_pipeline.joblib"
OUTPUT_PATH = ROOT / "week4_model_comparison.csv"
TRANSFORMER_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
N_REVIEWS = 300

if not DATA_PATH.exists():
    raise FileNotFoundError("Place IMDB Dataset.csv in the project root.")
if not SKLEARN_PATH.exists():
    raise FileNotFoundError("Place sentiment_pipeline.joblib inside the model folder.")

df = pd.read_csv(DATA_PATH)
required = {"review", "sentiment"}
if not required.issubset(df.columns):
    raise ValueError(f"Dataset must contain these columns: {sorted(required)}")

df = df.dropna(subset=["review", "sentiment"]).copy()
df["review"] = df["review"].astype(str)
df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
df = df[df["sentiment"].isin(["positive", "negative"])].copy()

# This reproduces the Week 2 80/20 stratified split.
X_train, X_test, y_train, y_test = train_test_split(
    df["review"],
    df["sentiment"],
    test_size=0.20,
    random_state=42,
    stratify=df["sentiment"],
)

if len(X_test) < N_REVIEWS:
    raise ValueError(f"Only {len(X_test)} test reviews are available.")

# A fixed first 300 rows makes the benchmark repeatable.
reviews = X_test.iloc[:N_REVIEWS].tolist()
actual = y_test.iloc[:N_REVIEWS].tolist()

sklearn_model = joblib.load(SKLEARN_PATH)
transformer = hf_pipeline(
    task="sentiment-analysis",
    model=TRANSFORMER_NAME,
    tokenizer=TRANSFORMER_NAME,
    device=-1,
)

# Warm-up is excluded from timing so model initialization/download is not
# counted as per-review inference time.
_ = sklearn_model.predict([reviews[0]])
_ = transformer(reviews[0], truncation=True, max_length=512)

start = time.perf_counter()
sklearn_predictions = sklearn_model.predict(reviews)
sklearn_seconds = time.perf_counter() - start

start = time.perf_counter()
transformer_outputs = transformer(
    reviews,
    truncation=True,
    max_length=512,
    batch_size=16,
)
transformer_seconds = time.perf_counter() - start

transformer_predictions = [
    "positive" if item["label"].upper() in ("POSITIVE", "LABEL_1") else "negative"
    for item in transformer_outputs
]

results = pd.DataFrame([
    {
        "Model": "TF-IDF + Logistic Regression (trained on IMDB)",
        "Reviews evaluated": N_REVIEWS,
        "Accuracy": accuracy_score(actual, sklearn_predictions),
        "Total inference time (seconds)": sklearn_seconds,
        "Average time per review (seconds)": sklearn_seconds / N_REVIEWS,
    },
    {
        "Model": "DistilBERT (pre-trained Hugging Face SST-2)",
        "Reviews evaluated": N_REVIEWS,
        "Accuracy": accuracy_score(actual, transformer_predictions),
        "Total inference time (seconds)": transformer_seconds,
        "Average time per review (seconds)": transformer_seconds / N_REVIEWS,
    },
])

results.to_csv(OUTPUT_PATH, index=False)
print("\nWEEK 4 MODEL COMPARISON")
print(results.to_string(index=False, formatters={
    "Accuracy": "{:.2%}".format,
    "Total inference time (seconds)": "{:.3f}".format,
    "Average time per review (seconds)": "{:.5f}".format,
}))
print(f"\nSaved results to: {OUTPUT_PATH}")
print(
    "\nFairness note: both models were evaluated on the same fixed 300 "
    "held-out reviews. Timing excludes model loading and first-call warm-up; "
    "the transformer uses batches of 16 on CPU."
)
