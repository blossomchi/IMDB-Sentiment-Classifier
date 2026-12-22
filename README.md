# NeuroNLP: IMDB Sentiment Analysis & Sentiment Studio

A machine-learning and natural-language-processing project that classifies movie reviews as **Positive** or **Negative**. The project progresses from a baseline classifier to improved TF-IDF models and an interactive Streamlit web application.

**Author:** Blossom Oyem  
**GitHub:** https://github.com/blossomchi  
**Portfolio:** https://blossomchi.github.io/  
**Repository:** https://github.com/blossomchi/IMDB-Sentiment-Classifier

---

## Project Overview

NeuroNLP explores how traditional machine-learning techniques can be used to analyze the sentiment expressed in written reviews. It uses the IMDB movie-review dataset and Scikit-learn models to classify reviews, evaluate model performance, and make predictions on new text.

The project is developed in stages:

- **Week 1 — Baseline sentiment classifier:** text cleaning, CountVectorizer and Logistic Regression.
- **Week 2 — Better features and evaluation:** TF-IDF, unigram and bigram comparisons, model evaluation, and a saved end-to-end pipeline.
- **Week 3 — Streamlit web application:** an interactive interface for analyzing one review or a batch of reviews uploaded as a CSV file.

## Project Goals

- Explore and prepare a real-world text dataset.
- Clean and transform review text for machine learning.
- Compare text-feature extraction approaches and classification models.
- Evaluate models with accuracy, precision, recall, F1-score and a confusion matrix.
- Inspect influential words and investigate misclassified examples.
- Save and reload a complete text-processing and prediction pipeline.
- Build an interactive web app for single-review and batch sentiment analysis.

## Dataset

The project uses the IMDB Movie Reviews dataset.

| Dataset information | Value |
|---|---:|
| Total reviews | 50,000 |
| Positive reviews | 25,000 |
| Negative reviews | 25,000 |
| Training samples | 40,000 |
| Testing samples | 10,000 |

The dataset CSV is not included in this repository. Obtain the dataset separately and place `IMDB Dataset.csv` in the project root before running the training scripts.

## Technologies and Libraries

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Regular expressions
- Joblib
- Streamlit

## Week 1 — Baseline Sentiment Classifier

### Method

1. Inspected the dataset dimensions, columns, data types, missing values and duplicates.
2. Cleaned review text by converting it to lowercase, removing HTML tags and punctuation, and normalizing whitespace.
3. Encoded sentiment labels as `positive = 1` and `negative = 0`.
4. Split the data into 80% training and 20% testing sets using `random_state=42` and stratification.
5. Used `CountVectorizer(max_features=10000)` to convert reviews into numerical features.
6. Trained a Logistic Regression classifier.
7. Evaluated the model and tested predictions on custom reviews.

### Baseline result

| Metric | Result |
|---|---:|
| Model | Logistic Regression |
| Feature extraction | CountVectorizer |
| Accuracy | 88.25% |
| Correct predictions | 8,825 |
| Incorrect predictions | 1,175 |
| Test samples | 10,000 |

### Week 1 outputs

The initial project generated charts for model accuracy, the confusion matrix and sentiment probabilities. These are stored in the `charts/` directory.

## Week 2 — Better Features and Honest Evaluation

Week 2 compared three model configurations using the same stratified train/test split:

1. TF-IDF unigrams with Logistic Regression.
2. TF-IDF unigrams and bigrams with Logistic Regression.
3. TF-IDF unigrams and bigrams with Multinomial Naive Bayes.

The best-performing configuration was TF-IDF unigrams and bigrams with Logistic Regression.

### Model comparison

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| TF-IDF unigrams + Logistic Regression | 90.14% | 89.79% | 90.58% | 90.18% |
| **TF-IDF unigrams + bigrams + Logistic Regression** | **90.84%** | **90.34%** | **91.46%** | **90.90%** |
| TF-IDF unigrams + bigrams + MultinomialNB | 88.64% | 88.90% | 88.30% | 88.60% |

The selected Week 2 model improved accuracy from **88.25% to 90.84%**, a gain of 2.59 percentage points on the same 10,000-review test set.

### Evaluation and interpretation

The work included a classification report, a confusion matrix, and an inspection of five misclassified reviews. The Logistic Regression coefficients were also used to identify words and word pairs associated with positive and negative sentiment.

The saved end-to-end pipeline includes the TF-IDF vectorizer and classifier, allowing raw review text to be passed directly to the model.

**Saved pipeline:** `model/sentiment_pipeline.joblib`

### Precision and recall

Precision measures how many reviews predicted as a particular sentiment were actually that sentiment. Recall measures how many of all reviews belonging to that sentiment the model successfully identified. The F1-score combines precision and recall into a single measure.

## Week 3 — Streamlit Sentiment Analyzer

Week 3 turns the saved Week 2 pipeline into an interactive web application.

### Application features

- **Single-review analysis:** enter a movie or product review and receive a positive or negative prediction.
- **Confidence estimate:** display the predicted class probability from `predict_proba`.
- **Input validation:** show a warning when the review is empty or contains fewer than three words.
- **Batch CSV analysis:** upload a CSV file and select the column containing review text.
- **Blank-row handling:** skip blank or missing review cells and report how many were skipped.
- **Results table:** display the original CSV data with predicted sentiment and confidence columns.
- **Sentiment chart:** visualize the positive and negative prediction counts.
- **CSV export:** download the analyzed data and predictions.

The model is loaded with Streamlit's `@st.cache_resource` so it is cached rather than loaded again on every interaction.

### Single-review testing

The application was launched successfully and tested with two sample reviews:

| Test input | Predicted sentiment | Displayed confidence |
|---|---|---:|
| Clearly positive review | Positive | 86.19% |
| Clearly negative review | Negative | 99.08% |

These are example predictions from the app, not overall model accuracy.

### Run the Streamlit application

From the project root, install the dependencies and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app expects the trained pipeline at:

```text
model/sentiment_pipeline.joblib
```

### Batch CSV test

A 20-review sample CSV can be used to test batch prediction. Upload the CSV in the **Batch CSV Analysis** tab, select the `review` column, and click **Analyze CSV Reviews**. The application should display the predictions, sentiment chart and CSV download control.

Before describing the batch workflow as fully validated, test it with the 20-review file and also test blank rows, an empty CSV and the download button.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/blossomchi/IMDB-Sentiment-Classifier.git
cd IMDB-Sentiment-Classifier
```

### 2. Create and activate a virtual environment (recommended)

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place `IMDB Dataset.csv` in the project root if you intend to run the training scripts.

### 5. Run the Streamlit app

```bash
streamlit run app.py
```

## Suggested Project Structure

The repository may contain the following files and folders as the project develops. Some training outputs are optional if only the Streamlit application is being run.

```text
IMDB-Sentiment-Classifier/
│
├── app.py
├── Task_1.py
├── Task_2_Updated.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── model/
│   ├── sentiment_pipeline.joblib
│   ├── sentiment_model.pkl
│   └── count_vectorizer.pkl
│
├── charts/
│   ├── chart_1_model_accuracy.png
│   ├── chart_2_confusion_matrix.png
│   ├── chart_3_sentiment_probabilities.png
│   ├── week2_confusion_matrix.png
│   └── week2_top_words.png
│
└── screenshots/
    ├── app_home.png
    ├── positive_prediction.png
    ├── negative_prediction.png
    └── batch_results.png
```

Your actual repository may differ depending on which optional outputs you choose to retain.

## Files Not to Commit

Do not commit the full IMDB dataset, virtual environment, Python cache folders or local IDE settings. A suggested `.gitignore` is:

```text
.venv/
venv/
__pycache__/
.idea/
*.pyc
IMDB Dataset.csv
```

Model files are useful for reproducibility and app deployment, but check their file sizes before pushing. GitHub blocks individual files larger than 100 MB.

## Limitations and Future Improvements

- Improve handling of sarcasm, negation and mixed opinions.
- Evaluate probability calibration rather than treating confidence as certainty.
- Test on reviews from sources beyond the IMDB dataset.
- Explore transformer-based NLP models.
- Add more robust batch-file validation and automated tests.
- Deploy the Streamlit app so it can be accessed online.

## Author

**Blossom Oyem**

- GitHub: https://github.com/blossomchi
- Portfolio: https://blossomchi.github.io/

## Project Status

- **Week 1:** Baseline sentiment classifier completed.
- **Week 2:** TF-IDF model comparison, evaluation and pipeline saving completed.
- **Week 3:** Streamlit application launched; single-review positive and negative tests passed. Batch CSV and error-handling tests remain to be completed.
