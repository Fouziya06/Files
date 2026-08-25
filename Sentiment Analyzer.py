# Product Review Sentiment Analyzer

import pandas as pd # type: ignore
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# STEP 1: Download NLTK resources

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")



# STEP 2: Load Dataset

df = pd.read_csv("product_reviews.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset columns:")
print(df.columns)

# STEP 3: Remove Missing Values

df = df.dropna(subset=["review", "sentiment"])


# STEP 4: Text Preprocessing using NLTK

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


def preprocess_text(text):

    # Convert to lowercase
    text = text.lower()

    # Tokenization
    words = word_tokenize(text)

    # Remove stopwords and non-alphabetic words
    words = [
        word for word in words
        if word.isalpha() and word not in stop_words
    ]

    # Stemming
    words = [stemmer.stem(word) for word in words]

    # Join words
    return " ".join(words)


df["clean_review"] = df["review"].apply(preprocess_text)


# STEP 5: Separate Input and Output

X = df["clean_review"]
y = df["sentiment"]


# STEP 6: Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# STEP 7: Convert Text into Numerical Features

vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# STEP 8: Train Machine Learning Model

model = LogisticRegression()

model.fit(X_train_tfidf, y_train)


# STEP 9: Make Predictions

y_pred = model.predict(X_test_tfidf)


# STEP 10: Evaluate Model

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# STEP 11: Predict New Product Reviews

def predict_sentiment(review):

    cleaned_review = preprocess_text(review)

    review_vector = vectorizer.transform([cleaned_review])

    prediction = model.predict(review_vector)

    return prediction[0]


# STEP 12: Test the Application


review1 = "This product is excellent and I really love it!"

review2 = "The product is terrible and completely useless."

review3 = "The product is okay but the quality could be better."


print("\nNew Review Predictions:")

print("Review:", review1)
print("Sentiment:", predict_sentiment(review1))

print("\nReview:", review2)
print("Sentiment:", predict_sentiment(review2))

print("\nReview:", review3)
print("Sentiment:", predict_sentiment(review3))