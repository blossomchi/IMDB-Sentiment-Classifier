import pandas as pd
import matplotlib.pyplot as plt
import re
from sklearn.model_selection import  train_test_split
from sklearn.feature_extraction.text import  CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import numpy as np

db = pd.read_csv("IMDB Dataset.csv")

#inspect
print("First five rows")
print(db.head(5))
print("Dimension")
print(db.shape)
print("Information:")
db.info()
print("description:")
print(db.describe())
print(db.dtypes)
print(db.describe(include="all"))
print("List the columns:")
print(db.columns.to_list())

#diagonis
print("missing values:")
print(db.isnull())
print(db.isnull().sum())

print("Duplicate value")
print(db.duplicated().value_counts())
print(db.duplicated().sum())

print("Check sentiment distribution")
print(db["sentiment"].value_counts())

print("First review")
print(db["review"].iloc[0])

print("Second review")
print(db["review"].iloc[1])

print("Third review")
print(db["review"].iloc[2])

#Calculate review length
db["review_length"] = db["review"].apply(len)
print("The first five review")
print(db["review_length"].head(5))

print("The description")
print(db["review_length"].describe())

plt.figure(figsize=(10,6))
plt.hist(db["review_length"], bins=50)

plt.title("Histogram of review_length")
plt.xlabel("Review length of character")
plt.ylabel("Number of reviews")

plt.show()

def clean_text(text):
    text = text.lower()

    # remove html tag
    text = re.sub(r"<br\s*/?>", " ", text)

    # remove punctuation
    text = re.sub(r"[^\w\s]", " ", text)

    #normalize multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


print("Originial review")
print(db["review"].iloc[0])

print("clean review")
print(clean_text(db["review"].iloc[0]))

print("learning text")
learn_text = "Hello <br />Blossom is learning machine Learning"
print(clean_text(learn_text))

learn_texts = "Hello! How are you? I'm learning NLP."
print(clean_text(learn_texts))


# Test three review

for i in range(3):
    print(f"\nClean Review {i + 1}")
    print(clean_text(db["review"].iloc[i]))

    print("-" * 80)

db["clean_review"] = db["review"].apply(clean_text)

print("Original and clean review:")
print(db[["review", "clean_review"]].head(3))

#validate the clean column
print("Missing value in clean review")
print(db["clean_review"].isnull().sum())

print("dataset dimension")
print(db.shape)

print("data type")
print(db[["review", "clean_review"]].dtypes)

print("length")
db["length"] = db["clean_review"].apply(len)

print("Clean length statis")
print(db["length"].describe())

# Label encoding

db["sentiment_encoded"] = db["sentiment"].map({
    "positive": 1,
    "negative": 0
})

# Display original and encoded sentiment
print("Original and encoded sentiment:")
print(db[["sentiment", "sentiment_encoded"]].head(10))

# Check encoded sentiment distribution
print("Encoded sentiment distribution:")
print(db["sentiment_encoded"].value_counts())

# Check for missing values after encoding
print("Missing values after encoding:")
print(db["sentiment_encoded"].isnull().sum())


#train and test split
X = db["clean_review"]
y = db["sentiment_encoded"]

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


print("Training and testing dataset size")

print("x_train size", x_train.shape)
print("x_test size", x_test.shape)
print("y_train size", y_train.shape)
print("y_test size", y_test.shape)

print("Training sentiment distribution")
print(y_train.value_counts())

print("testing sentiment distribution")
print(y_test.value_counts())


vectorize = CountVectorizer(max_features=10000)

x_train_vectorized = vectorize.fit_transform(x_train)

x_test_vectorized = vectorize.transform(x_test)

#inspect
print("vectorise training data shape")
print(x_train_vectorized.shape)

print("vectorise testing data shape")
print(x_test_vectorized.shape)

#inspect the vocabulary
print("vocabulary size")
print(len(vectorize.vocabulary_))

print("first 20 vocabulary")
print(list(vectorize.vocabulary_.keys())[:20])

print("the first review as numeric features")
print(x_train_vectorized[0].toarray())

print("Number of non-zero features")
print(x_train_vectorized[0].nnz)

model = LogisticRegression(max_iter=1000)

#train the mode
model.fit(x_train_vectorized, y_train)
print("Model training completed")

#model prediction
# Predict sentiment using the test dataset
y_pred = model.predict(x_test_vectorized)

print("First 20 actual sentiment labels:")
print(y_test.iloc[:20].to_list())

print("\nFirst 20 predicted sentiment labels:")
print(y_pred[:20])

accuracy = accuracy_score(y_test, y_pred)
print("accuracy model:", accuracy)

# CHART 1: Model Accuracy

correct_predictions = int(accuracy * len(y_test))
incorrect_predictions = len(y_test) - correct_predictions

categories = ["Correct Predictions", "Incorrect Predictions"]
values = [correct_predictions, incorrect_predictions]

plt.figure(figsize=(8, 5))

bars = plt.bar(categories, values)

plt.title("IMDB Sentiment Classifier - Prediction Accuracy")
plt.xlabel("Prediction Result")
plt.ylabel("Number of Reviews")

plt.bar_label(bars, fmt="%.0f")

plt.tight_layout()
plt.savefig("charts/chart_1_model_accuracy.png", dpi=300)
plt.show()

print("confusion matrix")
print(confusion_matrix(y_test, y_pred))

# CHART 2: Confusion Matrix Heatmap

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

plt.imshow(cm, interpolation="nearest")
plt.title("IMDB Sentiment Classifier - Confusion Matrix")
plt.colorbar()

classes = ["Negative", "Positive"]

plt.xticks([0, 1], classes)
plt.yticks([0, 1], classes)

plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.savefig("charts/chart_2_confusion_matrix.png", dpi=300)
plt.show()

print("classification report")
print(classification_report(y_test, y_pred, target_names=["negative", "positive"]))

def predict_Sentiment(text):
    cleaned = clean_text(text)

    vectorized = vectorize.transform([cleaned])

    prediction = model.predict(vectorized)[0]
    probabilities = model.predict_proba(vectorized)[0]

    label = " Positive" if prediction == 1 else "negative"

    negative_probability = probabilities[0] * 100
    positive_probability = probabilities[1] * 100

    print("Predicted Sentiment:", label)
    print(f"Negative probability: {negative_probability:.2f}%")
    print(f"Positive probability: {positive_probability:.2f}%")

    return label

review = "This movie was fantastic. i really enjoyed every monet"

result = predict_Sentiment(review)

print("New review", review)
print("Predicted sentiment", result)

# Test the model with five different reviews

test_reviews = [
    "This movie was fantastic. I really enjoyed every moment.",
    "The movie was boring and a complete waste of time.",
    "The actors delivered excellent performances.",
    "I hated this film. The story was terrible.",
    "The movie was not bad at all. I actually enjoyed it."
]

print("\nSENTIMENT PREDICTIONS")

# Save the trained model and vectorizer

joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorize, "count_vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")



for review in test_reviews:
    print("\nReview:", review)
    result = predict_Sentiment(review)

# CHART 3: Sentiment Probabilities for Five Reviews

negative_probs = []
positive_probs = []
review_labels = []

for i, review in enumerate(test_reviews):
    cleaned = clean_text(review)
    vectorized = vectorize.transform([cleaned])

    probabilities = model.predict_proba(vectorized)[0]

    negative_probs.append(probabilities[0] * 100)
    positive_probs.append(probabilities[1] * 100)

    review_labels.append(f"Review {i + 1}")


x = np.arange(len(test_reviews))
width = 0.35

plt.figure(figsize=(11, 6))

plt.bar(x - width/2, negative_probs, width, label="Negative")
plt.bar(x + width/2, positive_probs, width, label="Positive")

plt.title("Sentiment Probabilities for Five Movie Reviews")
plt.xlabel("Movie Reviews")
plt.ylabel("Estimated Probability (%)")

plt.xticks(x, review_labels)
plt.ylim(0, 100)
plt.legend()

plt.tight_layout()
plt.savefig("charts/chart_3_sentiment_probabilities.png", dpi=300)
plt.show()