"""Simple command-line entry point for the Email Spam Detection project."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    print("EMAIL SPAM DETECTION")
    print("1. Train/evaluate the model")
    print("2. Predict a message (train first if needed)")
    choice = input("Choose 1 or 2: ").strip()
    script = "train_model.py" if choice == "1" else "predict.py" if choice == "2" else None
    if script is None:
        print("Please choose 1 or 2.")
        return
    subprocess.run([sys.executable, str(ROOT / script)], check=False)

if __name__ == "__main__":
    main()
