# NeuroNLP: Semantic Text Intelligence & Sentiment Studio

A machine-learning and natural-language-processing project that classifies movie reviews as **Positive** or **Negative**. NeuroNLP progresses from traditional text classification to an interactive Streamlit application and a comparison with a pre-trained Hugging Face transformer.

**Author:** Blossom Oyem  
**GitHub:** https://github.com/blossomchi  
**Portfolio:** https://blossomchi.github.io/  
**Repository:** https://github.com/blossomchi/IMDB-Sentiment-Classifier

---

## Project Overview

NeuroNLP explores sentiment analysis through two approaches:

1. A TF-IDF + Logistic Regression pipeline trained on IMDB movie reviews.
2. DistilBERT, a pre-trained transformer fine-tuned for sentiment analysis on SST-2 and loaded through Hugging Face.

The project is developed in four stages:

- **Week 1 — Baseline sentiment classifier:** text cleaning, CountVectorizer and Logistic Regression.
- **Week 2 — Better features and honest evaluation:** TF-IDF unigram/bigram comparisons, model evaluation and a saved end-to-end pipeline.
- **Week 3 — Streamlit sentiment analyzer:** single-review analysis and batch CSV predictions.
- **Week 4 — Pre-trained transformer comparison:** Hugging Face DistilBERT integration, side-by-side predictions and measured accuracy and inference speed.

## Project Goals

- Explore and prepare a real-world text dataset.
- Clean and transform review text for machine learning.
- Compare text-feature extraction approaches and classification models.
- Evaluate models using accuracy, precision, recall, F1-score and a confusion matrix.
- Build an interactive application for single-review and batch sentiment analysis.
- Integrate a pre-trained transformer from Hugging Face.
- Compare traditional machine learning and transformer inference on the same test examples.

## Dataset

The project uses the IMDB Movie Reviews dataset.

| Dataset information | Value |
|---|---:|
| Total reviews | 50,000 |
| Positive reviews | 25,000 |
| Negative reviews | 25,000 |
| Training samples | 40,000 |
| Testing samples | 10,000 |

The dataset CSV is not included in this repository. Obtain it separately and place `IMDB Dataset.csv` in the project root before running scripts that require it.

## Technologies and Libraries

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit
- Hugging Face Transformers
- PyTorch

---

## Week 1 — Baseline Sentiment Classifier

### Method

1. Inspected dataset dimensions, columns, data types, missing values and duplicates.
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

The initial project generated charts for model accuracy, the confusion matrix and sentiment probabilities. These are stored in the `charts/` directory.

## Week 2 — Better Features and Honest Evaluation

Week 2 compared three model configurations using the same stratified train/test split:

1. TF-IDF unigrams with Logistic Regression.
2. TF-IDF unigrams and bigrams with Logistic Regression.
3. TF-IDF unigrams and bigrams with Multinomial Naive Bayes.

### Model comparison

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| TF-IDF unigrams + Logistic Regression | 90.14% | 89.79% | 90.58% | 90.18% |
| **TF-IDF unigrams + bigrams + Logistic Regression** | **90.84%** | **90.34%** | **91.46%** | **90.90%** |
| TF-IDF unigrams + bigrams + MultinomialNB | 88.64% | 88.90% | 88.30% | 88.60% |

The selected Week 2 model improved accuracy from **88.25% to 90.84%**, a gain of 2.59 percentage points on the 10,000-review test set.

The work included a classification report, confusion matrix, inspection of five misclassified reviews and analysis of influential positive and negative words using Logistic Regression coefficients.

**Saved pipeline:** `model/sentiment_pipeline.joblib`

The saved end-to-end pipeline includes the TF-IDF vectorizer and classifier, allowing raw review text to be passed directly to the model.

### Precision, recall and F1-score

Precision measures how many reviews predicted as a particular sentiment were actually that sentiment. Recall measures how many of all reviews belonging to that sentiment the model successfully identified. The F1-score combines precision and recall into a single measure.

## Week 3 — Streamlit Sentiment Analyzer

Week 3 turns the saved Week 2 pipeline into an interactive web application.

### Application features

- **Single-review analysis:** enter a movie or product review and receive a positive or negative prediction.
- **Confidence estimate:** display the predicted class probability from `predict_proba`.
- **Input validation:** warn when a review is empty or contains fewer than three words.
- **Batch CSV analysis:** upload a CSV file and select the column containing review text.
- **Blank-row handling:** skip blank or missing review cells and report how many were skipped.
- **Results table:** display the original CSV data with predicted sentiment and confidence columns.
- **Sentiment chart:** visualize positive and negative prediction counts.
- **CSV export:** download the analyzed data and predictions.

The trained model is loaded with Streamlit's `@st.cache_resource` so it is cached rather than loaded again on every interaction.

### Week 3 testing

- The app launched successfully.
- Positive and negative single-review examples were tested.
- A sample CSV containing 20 reviews was uploaded and all 20 reviews were successfully analyzed.
- The app displayed predicted sentiment and confidence values in the results table.

Example single-review confidence values are individual prediction scores, not overall model accuracy.

## Week 4 — Compare with a Pre-trained Transformer

Week 4 integrates a pre-trained Hugging Face transformer and compares it with the project's trained TF-IDF + Logistic Regression pipeline.

### Models compared

**Project-trained model**
- TF-IDF feature extraction with unigram and bigram features.
- Logistic Regression classifier.
- Trained on the IMDB movie-review training data.
- Loaded from `model/sentiment_pipeline.joblib`.

**Pre-trained transformer**
- DistilBERT: `distilbert-base-uncased-finetuned-sst-2-english`.
- Loaded using the Hugging Face `transformers` sentiment-analysis pipeline.
- Fine-tuned for positive/negative sentiment on SST-2.
- Inference uses truncation to handle long reviews.

### Streamlit comparison mode

The app includes a **Compare Models** mode. Both models analyze the same entered review and display their predicted sentiment and model confidence/score side by side. The transformer is cached with `@st.cache_resource` to avoid reloading it on every interaction.

The app also retains the single-review and batch CSV workflows.

### Benchmark methodology

Both models were evaluated on the **same fixed 300 held-out IMDB test reviews**. Accuracy was calculated against the known IMDB sentiment labels.

Inference timing excludes model loading and first-call warm-up. DistilBERT was run in batches of 16 on CPU. The benchmark measures prediction time for the evaluated workload; results may differ on other computers, hardware and batch sizes.

### Week 4 benchmark results

| Model | Reviews evaluated | Accuracy | Total inference time | Average time per review |
|---|---:|---:|---:|---:|
| **TF-IDF + Logistic Regression (trained on IMDB)** | 300 | **90.67%** | **0.392 s** | **0.00131 s** |
| DistilBERT (pre-trained Hugging Face SST-2) | 300 | 90.00% | 184.936 s | 0.61645 s |

### Interpretation

On this 300-review sample, the project-trained Logistic Regression model achieved 90.67% accuracy, compared with 90.00% for DistilBERT, a difference of 0.67 percentage points. The Logistic Regression model averaged 0.00131 seconds per review, while DistilBERT averaged 0.61645 seconds per review in this CPU benchmark. This demonstrates that a traditional model trained on domain-relevant data can remain competitive and substantially more computationally efficient for this particular task and evaluation setup.

This result does not prove that Logistic Regression is generally more accurate than transformers. The benchmark uses a limited sample of 300 reviews, and the models were trained on different datasets and use different architectures. Further evaluation on larger and external datasets, additional metrics and other hardware would provide a broader comparison.

**Benchmark output:** `week4_model_comparison.csv`  
**Benchmark script:** `benchmark_week4.py`

---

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

Use the project's updated `requirements.txt`:

```bash
pip install -r requirements.txt
```

The project dependencies include Streamlit, pandas, joblib, scikit-learn, NumPy, SciPy, Transformers and PyTorch. Install a PyTorch build appropriate for your hardware and Python environment if the requirements file does not specify one.

### 4. Add the required files

For the Streamlit app, ensure the saved pipeline exists at:

```text
model/sentiment_pipeline.joblib
```

To run the benchmark, also place `IMDB Dataset.csv` in the project root. The dataset is not committed to this repository.

### 5. Run the Streamlit app

```bash
streamlit run app.py
```

The first use of DistilBERT requires an internet connection to download the model files from Hugging Face. The model is cached locally after downloading.

### 6. Run the Week 4 benchmark

```bash
python benchmark_week4.py
```

The script evaluates both models on the same 300 held-out reviews and writes the comparison results to:

```text
week4_model_comparison.csv
```

## Suggested Project Structure

The repository may contain the following files and folders. Optional training outputs may differ depending on which files are retained.

```text
IMDB-Sentiment-Classifier/
│
├── app.py
├── benchmark_week4.py
├── Task_1.py
├── Task_2_Updated.py
├── README.md
├── requirements.txt
├── week4_model_comparison.csv
├── .gitignore
│
├── model/
│   └── sentiment_pipeline.joblib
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
    ├── batch_results.png
    └── week4_model_comparison.png
```

Your actual repository may differ depending on which optional outputs you choose to retain. Keep the benchmark CSV if you want to publish the measured results alongside the README.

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

Check model and other file sizes before pushing. GitHub blocks individual files larger than 100 MB. If a model artifact exceeds this limit, use an appropriate large-file storage option rather than committing it directly.

## Limitations and Future Improvements

- Evaluate both models on a larger test set and on reviews from sources beyond IMDB.
- Report additional metrics such as precision, recall, F1-score and a confusion matrix for the Week 4 comparison.
- Investigate confidence calibration rather than treating confidence as certainty.
- Improve handling of sarcasm, negation and mixed opinions.
- Compare CPU and GPU inference where suitable hardware is available.
- Explore domain-adapted transformer fine-tuning on IMDB training data.
- Add automated tests and deploy the Streamlit application online.

## Author

**Blossom Oyem**

- GitHub: https://github.com/blossomchi
- Portfolio: https://blossomchi.github.io/

## Project Status

- **Week 1:** Baseline sentiment classifier completed.
- **Week 2:** TF-IDF model comparison, evaluation and pipeline saving completed.
- **Week 3:** Streamlit application launched; single-review tests and 20-review batch CSV analysis completed.
- **Week 4:** Hugging Face DistilBERT integrated; side-by-side app comparison tested; 300-review benchmark completed and documented.

The short demo video and final internship submission are the remaining presentation tasks.
