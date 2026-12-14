# EMAIL SPAM DETECTION — TF-IDF + NAIVE BAYES
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score
)

data = {
    "email": [
        "Congratulations you won a free prize",
        "Claim your cash reward now",
        "Win a free mobile phone today",
        "Urgent claim your lottery money",
        "Get a free gift card now",
        "You have won a cash prize",
        "Limited offer click to claim reward",
        "Earn money quickly from home",
        "Free entry into our prize draw",
        "Exclusive offer claim your bonus",
        "Hello how are you today",
        "Please find the meeting notes attached",
        "Can we schedule a meeting tomorrow",
        "Thank you for your email",
        "Your assignment deadline is Friday",
        "Please review the attached document",
        "The project meeting starts at ten",
        "I will call you this evening",
        "Your application has been received",
        "Let us discuss the project tomorrow"
    ],
    "label": ["Spam"] * 10 + ["Not Spam"] * 10
}

df = pd.DataFrame(data)

X_train, X_test, y_train, y_test = train_test_split(
    df["email"], df["label"], test_size=0.25,
    random_state=42, stratify=df["label"]
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", MultinomialNB(alpha=1.0))
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print("Precision:", precision_score(
    y_test, predictions, pos_label="Spam", zero_division=0))
print("Recall:", recall_score(
    y_test, predictions, pos_label="Spam", zero_division=0))
print("F1:", f1_score(
    y_test, predictions, pos_label="Spam", zero_division=0))
print(classification_report(y_test, predictions, zero_division=0))

print("Confusion matrix (labels: Not Spam, Spam):")
print(confusion_matrix(y_test, predictions, labels=["Not Spam", "Spam"]))

new_emails = [
    "Congratulations you won a free cash prize",
    "Please attend our project meeting tomorrow"
]

for email, label in zip(new_emails, model.predict(new_emails)):
    print(f"{email!r} => {label}")
