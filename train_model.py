"""Train and evaluate a baseline email spam classifier."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "spam.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "spam_classifier.joblib"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("spam.csv not found. Place the dataset in the project root.")
    data = pd.read_csv(DATA_PATH)
    required = {"label", "text"}
    if not required.issubset(data.columns):
        raise ValueError("spam.csv must contain columns named 'label' and 'text'.")
    data = data.dropna(subset=["label", "text"])
    data["label"] = data["label"].astype(str).str.lower().str.strip()
    data["text"] = data["text"].astype(str).str.strip()
    data = data[data["label"].isin(["ham", "spam"])]
    if data["label"].nunique() != 2 or data["label"].value_counts().min() < 2:
        raise ValueError("The dataset needs at least two examples of both ham and spam.")

    X_train, X_test, y_train, y_test = train_test_split(
        data["text"], data["label"], test_size=0.25, random_state=42, stratify=data["label"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))),
        ("classifier", MultinomialNB())
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Dataset rows: {len(data)}")
    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
    print("\\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix (labels: ham, spam):")
    print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\\nSaved trained model to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
