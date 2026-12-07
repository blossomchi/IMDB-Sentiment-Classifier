# IMDB Movie Review Sentiment Classifier

## Project Overview

This project implements a Machine Learning-based Sentiment Analysis system that classifies IMDB movie reviews as either **Positive** or **Negative**.

The project uses Natural Language Processing (NLP) techniques to preprocess movie reviews, extract numerical text features, train a Logistic Regression model, and predict the sentiment of new reviews.

## Project Objectives

- Explore and understand the IMDB movie review dataset.
- Perform text cleaning and preprocessing.
- Convert text into numerical features using CountVectorizer.
- Train a supervised Machine Learning classification model.
- Evaluate model performance using classification metrics.
- Predict the sentiment of new movie reviews.

## Dataset

The project uses the IMDB Movie Reviews dataset.

| Dataset Information | Value |
|---|---:|
| Total reviews | 50,000 |
| Positive reviews | 25,000 |
| Negative reviews | 25,000 |
| Training samples | 40,000 |
| Testing samples | 10,000 |

**Note:** The dataset CSV file is not included in this repository. Place `IMDB Dataset.csv` in the project directory before running the script.

## Technologies and Libraries

- Python
- Pandas
- Matplotlib
- Scikit-learn
- Regular Expressions (re)
- Joblib
- NumPy

## Methodology

### 1. Data Inspection and Exploratory Data Analysis
- Inspected dataset dimensions, columns and data types.
- Checked missing values and duplicate records.
- Examined positive and negative sentiment distribution.
- Analyzed movie review lengths.

### 2. Text Preprocessing
- Converted text to lowercase.
- Removed HTML tags.
- Removed punctuation.
- Normalized multiple spaces.
- Created a cleaned review column.

### 3. Label Encoding

Converted sentiment labels into numerical values:

- Positive = 1
- Negative = 0

### 4. Train-Test Split

The dataset was divided into:
- 80% training data.
- 20% testing data.

Used `random_state=42` and stratified splitting.

### 5. Feature Extraction

Used `CountVectorizer` with a maximum vocabulary size of 10,000 features to convert text reviews into numerical representations.

### 6. Model Training

Trained a Logistic Regression classifier using the extracted text features.

### 7. Model Evaluation

Evaluated the trained model using:
- Accuracy Score
- Confusion Matrix
- Classification Report
- Precision
- Recall
- F1-score

### 8. Custom Predictions

Implemented a custom prediction function that accepts new movie reviews and returns:
- Predicted sentiment.
- Estimated negative probability.
- Estimated positive probability.

## Model Performance

| Evaluation Metric | Result |
|---|---:|
| Model | Logistic Regression |
| Accuracy | 88.25% |
| Correct predictions | 8,825 |
| Incorrect predictions | 1,175 |
| Test samples | 10,000 |

## Project Visualizations

The project includes three visualizations:

1. **Model Accuracy:** Compares correct and incorrect predictions.
2. **Confusion Matrix:** Shows correctly and incorrectly classified positive and negative reviews.
3. **Sentiment Probabilities:** Compares estimated positive and negative probabilities for five sample reviews.

The charts are available in the `charts/` directory.

## Project Structure

```text
IMDB-Sentiment-Classifier/
│
├── Task_1.py
├── README.md
├── requirements.txt
├── IMDB Dataset.csv
│
├── sentiment_model.pkl
├── count_vectorizer.pkl
│
└── charts/
    ├── chart_1_model_accuracy.png
    ├── chart_2_confusion_matrix.png
    └── chart_3_sentiment_probabilities.png
```

The dataset CSV is excluded from the repository unless separately required.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/IMDB-Sentiment-Classifier.git
```

### 2. Navigate into the Project

```bash
cd IMDB-Sentiment-Classifier
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Dataset

Place `IMDB Dataset.csv` in the project directory.

### 5. Run the Python Script

```bash
python Task_1.py
```

The script trains the classifier, evaluates its performance, generates visualizations, makes sample predictions, and saves the trained model and vectorizer.

## Saved Model Files

- `sentiment_model.pkl`: Saved Logistic Regression model.
- `count_vectorizer.pkl`: Saved CountVectorizer.

These files can be loaded later using Joblib for further development.

## Future Improvements

- Experiment with TF-IDF feature extraction.
- Compare Logistic Regression with other classification algorithms.
- Improve the model's handling of negation and context.
- Explore advanced NLP techniques and deep learning.
- Develop a simple web application for real-time sentiment prediction.

## Author

Blossom Oyem

GitHub: https://github.com/blossomchi

Portfolio: https://blossomchi.github.io/

Project Status

Completed initial sentiment classification implementation, model evaluation, custom predictions and visualizations. Further improvements are planned.