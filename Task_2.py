"""
NeuroNLP: Semantic Text Intelligence & Sentiment Studio
Week 2 — Better Features and Honest Evaluation

Dataset required:
    IMDB Dataset.csv

Expected columns:
    review, sentiment

Run:
    python Task_2.py

Outputs:
    charts/week2_confusion_matrix.png
    charts/week2_top_words.png
    model/sentiment_pipeline.joblib
    week2_model_comparison.csv
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


# ------------------------------------------------------------
# 1. Project folders and dataset
# ------------------------------------------------------------

DATA_PATH = Path("IMDB Dataset.csv")
CHART_DIR = Path("charts")
MODEL_DIR = Path("model")

# The charts folder already exists.
# Create the model folder if it does not exist.
MODEL_DIR.mkdir(exist_ok=True)

# Check that the dataset exists.
if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Dataset not found. Place 'IMDB Dataset.csv' "
        "in the same folder as this Python file."
    )

db = pd.read_csv(DATA_PATH)

required_columns = {"review", "sentiment"}
missing_columns = required_columns - set(db.columns)
if missing_columns:
    raise ValueError(f"Dataset is missing required columns: {missing_columns}")

db = db.dropna(subset=["review", "sentiment"]).copy()
db["review"] = db["review"].astype(str)
db["sentiment"] = db["sentiment"].astype(str).str.lower().str.strip()

# Keep only the two expected labels.
db = db[db["sentiment"].isin(["positive", "negative"])].copy()

if db.empty:
    raise ValueError("No rows with 'positive' or 'negative' sentiment were found.")

print("=" * 65)
print("NEURONLP — WEEK 2: BETTER FEATURES AND HONEST EVALUATION")
print("=" * 65)
print("\nDataset shape:", db.shape)
print("\nSentiment distribution:")
print(db["sentiment"].value_counts())


# ------------------------------------------------------------
# 2. Prepare features and labels
# ------------------------------------------------------------

X = db["review"]
y = db["sentiment"]

# Use exactly the same split for all three model variations.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nTraining reviews:", len(X_train))
print("Testing reviews:", len(X_test))


# ------------------------------------------------------------
# 3. Build and compare three model variations
# ------------------------------------------------------------

models = {
    "TF-IDF Unigrams + Logistic Regression": make_pipeline(
        TfidfVectorizer(ngram_range=(1, 1), min_df=2, max_features=50000),
        LogisticRegression(max_iter=1000, random_state=42),
    ),

    "TF-IDF Unigrams + Bigrams + Logistic Regression": make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000),
        LogisticRegression(max_iter=1000, random_state=42),
    ),

    "TF-IDF Unigrams + Bigrams + MultinomialNB": make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000),
        MultinomialNB(),
    ),
}

results = []
trained_models = {}
predictions = {}

for model_name, pipeline in models.items():
    print("\n" + "-" * 65)
    print("Training:", model_name)

    pipeline.fit(X_train, y_train)
    y_prediction = pipeline.predict(X_test)

    trained_models[model_name] = pipeline
    predictions[model_name] = y_prediction

    accuracy = accuracy_score(y_test, y_prediction)
    precision = precision_score(
        y_test, y_prediction, pos_label="positive", zero_division=0
    )
    recall = recall_score(
        y_test, y_prediction, pos_label="positive", zero_division=0
    )
    f1 = f1_score(
        y_test, y_prediction, pos_label="positive", zero_division=0
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision (positive)": precision,
        "Recall (positive)": recall,
        "F1 Score (positive)": f1,
    })

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")


# ------------------------------------------------------------
# 4. Display and save the comparison table
# ------------------------------------------------------------

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by=["F1 Score (positive)", "Accuracy"],
    ascending=False,
).reset_index(drop=True)

comparison_path = Path("week2_model_comparison.csv")
results_df.to_csv(comparison_path, index=False)

print("\n" + "=" * 65)
print("MODEL COMPARISON — RANKED BY POSITIVE-CLASS F1")
print("=" * 65)
print(results_df.to_string(index=False))
print(f"\nComparison table saved to: {comparison_path}")


# ------------------------------------------------------------
# 5. Select the best overall model
# ------------------------------------------------------------

best_model_name = results_df.loc[0, "Model"]
best_pipeline = trained_models[best_model_name]
best_predictions = predictions[best_model_name]

print("\nBest overall model:", best_model_name)


# ------------------------------------------------------------
# 6. Classification report and confusion matrix
# ------------------------------------------------------------

print("\nClassification report for the best model:")
print(
    classification_report(
        y_test,
        best_predictions,
        labels=["negative", "positive"],
        target_names=["Negative", "Positive"],
        zero_division=0,
    )
)

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=["negative", "positive"],
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "Positive"],
)

fig, ax = plt.subplots(figsize=(7, 6))
display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=True,
)
ax.set_title(f"Week 2 Confusion Matrix\n{best_model_name}")
plt.tight_layout()

confusion_chart_path = CHART_DIR / "week2_confusion_matrix.png"
plt.savefig(confusion_chart_path, dpi=300, bbox_inches="tight")
plt.show()

print("Confusion matrix chart saved to:", confusion_chart_path)


# ------------------------------------------------------------
# 7. Find the 15 most positive and negative words
# ------------------------------------------------------------
# Logistic Regression has coefficients (coef_). MultinomialNB does
# not expose Logistic Regression coefficients. Therefore, this section
# uses the best-performing Logistic Regression variation for the
# coefficient-based word interpretation chart.

logistic_names = [
    name for name in trained_models
    if "Logistic Regression" in name
]

best_logistic_name = max(
    logistic_names,
    key=lambda name: f1_score(
        y_test,
        predictions[name],
        pos_label="positive",
        zero_division=0,
    ),
)

logistic_pipeline = trained_models[best_logistic_name]
tfidf = logistic_pipeline.named_steps["tfidfvectorizer"]
logistic_model = logistic_pipeline.named_steps["logisticregression"]

feature_names = tfidf.get_feature_names_out()
coefficients = logistic_model.coef_[0]

top_positive_indices = np.argsort(coefficients)[-15:]
top_negative_indices = np.argsort(coefficients)[:15]

top_positive_words = feature_names[top_positive_indices]
top_positive_values = coefficients[top_positive_indices]

top_negative_words = feature_names[top_negative_indices]
top_negative_values = coefficients[top_negative_indices]

print("\n15 words/features most associated with positive sentiment:")
for word, value in zip(top_positive_words[::-1], top_positive_values[::-1]):
    print(f"{word:25s} {value:.4f}")

print("\n15 words/features most associated with negative sentiment:")
for word, value in zip(top_negative_words, top_negative_values):
    print(f"{word:25s} {value:.4f}")

fig, ax = plt.subplots(figsize=(11, 9))

negative_order = np.argsort(top_negative_values)
positive_order = np.argsort(top_positive_values)

negative_words_plot = top_negative_words[negative_order]
negative_values_plot = top_negative_values[negative_order]

positive_words_plot = top_positive_words[positive_order]
positive_values_plot = top_positive_values[positive_order]

# Negative coefficients are plotted to the left; positive coefficients
# are plotted to the right on the same horizontal axis.
ax.barh(
    negative_words_plot,
    negative_values_plot,
    label="More associated with negative reviews",
)
ax.barh(
    positive_words_plot,
    positive_values_plot,
    label="More associated with positive reviews",
)

ax.axvline(0, linewidth=1)
ax.set_title(
    "Words Most Associated with Positive and Negative Sentiment\n"
    f"Using {best_logistic_name}"
)
ax.set_xlabel("Logistic Regression coefficient")
ax.set_ylabel("Word or word pair")
ax.legend()
plt.tight_layout()

top_words_chart_path = CHART_DIR / "week2_top_words.png"
plt.savefig(top_words_chart_path, dpi=300, bbox_inches="tight")
plt.show()

print("Top-words chart saved to:", top_words_chart_path)


# ------------------------------------------------------------
# 8. Inspect five reviews the best model classified incorrectly
# ------------------------------------------------------------

error_rows = pd.DataFrame({
    "Review": X_test,
    "Actual": y_test,
    "Predicted": best_predictions,
})

misclassified = error_rows[
    error_rows["Actual"] != error_rows["Predicted"]
].head(5)

print("\n" + "=" * 65)
print("FIVE MISCLASSIFIED REVIEWS — READ AND LOOK FOR PATTERNS")
print("=" * 65)

if misclassified.empty:
    print("The model made no errors on this test set.")
else:
    for number, (_, row) in enumerate(misclassified.iterrows(), start=1):
        print(f"\nReview {number}")
        print("Actual sentiment:   ", row["Actual"])
        print("Predicted sentiment:", row["Predicted"])
        print("Review text:")
        print(row["Review"])
        print("-" * 65)


# ------------------------------------------------------------
# 9. Save the complete best pipeline
# ------------------------------------------------------------

pipeline_path = MODEL_DIR / "sentiment_pipeline.joblib"
joblib.dump(best_pipeline, pipeline_path)

print("\nBest pipeline saved to:", pipeline_path)


# ------------------------------------------------------------
# 10. Reload the saved pipeline and test raw text
# ------------------------------------------------------------

loaded_pipeline = joblib.load(pipeline_path)

sample_reviews = [
    "This movie was absolutely wonderful. The acting was excellent.",
    "The film was boring, disappointing, and a waste of time.",
    "The story was not bad and I enjoyed some parts.",
]

print("\n" + "=" * 65)
print("TESTING THE RELOADED PIPELINE WITH RAW TEXT")
print("=" * 65)

for review in sample_reviews:
    prediction = loaded_pipeline.predict([review])[0]

    print("\nReview:", review)
    print("Predicted sentiment:", prediction)

    if hasattr(loaded_pipeline, "predict_proba"):
        probabilities = loaded_pipeline.predict_proba([review])[0]
        class_names = loaded_pipeline.classes_

        for class_name, probability in zip(class_names, probabilities):
            print(f"{class_name.capitalize()} probability: {probability * 100:.2f}%")


# ------------------------------------------------------------
# 11. Compare against the Week 1 baseline
# ------------------------------------------------------------

WEEK_1_ACCURACY = 0.8825  # Week 1 accuracy: 88.25%

best_accuracy = accuracy_score(y_test, best_predictions)
best_f1 = f1_score(
    y_test,
    best_predictions,
    pos_label="positive",
    zero_division=0,
)

print("\n" + "=" * 65)
print("WEEK 1 BASELINE COMPARISON")
print("=" * 65)
print(f"Week 1 accuracy: {WEEK_1_ACCURACY:.2%}")
print(f"Week 2 best accuracy: {best_accuracy:.2%}")
print(f"Week 2 best positive-class F1: {best_f1:.4f}")

if best_accuracy > WEEK_1_ACCURACY:
    print("The Week 2 best model beats the Week 1 accuracy baseline.")
elif np.isclose(best_accuracy, WEEK_1_ACCURACY):
    print("The Week 2 best model matches the Week 1 accuracy baseline.")
else:
    print("The Week 2 best model does not beat the Week 1 accuracy baseline.")
    print("Do not change the result; report the comparison honestly.")

print("\nAll Week 2 steps completed.")
