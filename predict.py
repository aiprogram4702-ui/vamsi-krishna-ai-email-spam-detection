"""Predict whether a message is spam or legitimate (ham)."""
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "spam_classifier.joblib"

def main():
    if not MODEL_PATH.exists():
        print("Model not found. First run: python train_model.py")
        return
    model = joblib.load(MODEL_PATH)
    message = input("Enter an email or message: ").strip()
    if not message:
        print("Please enter a non-empty message.")
        return
    prediction = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]
    classes = list(model.classes_)
    confidence = probabilities[classes.index(prediction)]
    label = "SPAM" if prediction == "spam" else "LEGITIMATE (HAM)"
    print(f"Prediction: {label}")
    print(f"Model confidence: {confidence:.1%}")
    print("Note: confidence is not a guarantee that the prediction is correct.")

if __name__ == "__main__":
    main()
