import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("spam_email.csv")

print(df.head())

df = df.dropna()

X = df["email"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = LogisticRegression()

model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

email1 = "Congratulations! You won a free prize. Click here to claim now."

email2 = "Please send me the project report before tomorrow."

email1_vector = vectorizer.transform([email1])
email2_vector = vectorizer.transform([email2])

prediction1 = model.predict(email1_vector)
prediction2 = model.predict(email2_vector)

print("\nEmail 1:")
print(email1)
print("Prediction:", prediction1[0])

print("\nEmail 2:")
print(email2)
print("Prediction:", prediction2[0])

new_email = input("\nEnter an email to classify: ")

new_email_vector = vectorizer.transform([new_email])

prediction = model.predict(new_email_vector)

print("Prediction:", prediction[0])