# 📧 Email Spam Detection

A machine learning project that classifies messages as **SPAM** or **HAM** (not spam) using TF-IDF text features and classic classifiers (Naive Bayes, Logistic Regression, Linear SVM). The best model reaches about **98.5% accuracy** and **0.94 spam F1** on a held-out test set.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ❓ Problem statement

Spam messages waste time, clutter inboxes, and are often used for phishing and fraud. Filtering them by hand doesn't scale, and fixed keyword rules are easy for spammers to get around. This project builds a machine learning model that learns from labelled examples to tell spam from legitimate messages automatically.

## 🎯 Objectives

1. Prepare and clean a real, labelled dataset of spam and legitimate messages.
2. Explore the data to understand class balance and the words typical of spam.
3. Turn text into numerical features with TF-IDF.
4. Train and compare several classifiers (Naive Bayes, Logistic Regression, Linear SVM).
5. Evaluate them with accuracy, precision, recall and F1, taking class imbalance into account.
6. Provide a simple, reusable tool that classifies new messages.

---

## 📂 Project structure

```
email-spam-detection/
├── main.py                      # Single entry point (train / predict / demo / interactive)
├── train_model.py               # Loads data, trains & compares models, saves the best one
├── predict.py                   # Loads the saved model and classifies new messages
├── Email_Spam_Detection.ipynb   # Step-by-step notebook with EDA, charts and evaluation
├── spam.csv                     # Dataset (SMS Spam Collection, 5,572 labelled messages)
├── requirements.txt             # Python dependencies
├── project-output.png           # Screenshot: training + prediction output
├── model-results.png            # Screenshot: model comparison + confusion matrix
├── .gitignore
└── README.md
```

`models/` is created automatically when you train and is ignored by git.

---

## 🚀 Getting started

### 1. Clone and install

```bash
# Click the green "Code" button on this page to copy the repository URL, then:
git clone <repository-url>
cd <repository-folder>

python -m venv venv
# Windows: venv\Scripts\activate
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Train the model

```bash
python main.py train
# or
python train_model.py
```

This compares three models, prints their metrics, and saves the best to `models/spam_model.joblib` (with a `metrics.json` summary).

### 3. Make predictions

```bash
# A single message
python main.py predict "Congratulations! You won a FREE iPhone. Click here to claim."

# Many messages from a text file (one per line)
python main.py predict --file emails.txt

# Built-in sample messages
python main.py demo

# Interactive mode: type messages, get answers
python main.py
```

`predict.py` can also be run on its own: `python predict.py "your message"`.

### 4. Explore the notebook

```bash
jupyter notebook Email_Spam_Detection.ipynb
```

---

## 🧠 How it works

1. **Load and clean.** Duplicates and empty columns are removed. Text is lowercased, URLs, email addresses, currency symbols and numbers are replaced with tokens (`urltoken`, `emailtoken`, `moneytoken`, `numtoken`), and punctuation is stripped.
2. **Vectorize.** `TfidfVectorizer` with English stop-word removal, unigrams + bigrams, and sublinear term frequency.
3. **Train and compare.** Multinomial Naive Bayes, Logistic Regression and Linear SVM are trained on an 80/20 stratified split.
4. **Select.** The model with the highest **F1 score on the spam class** is saved. F1 is used rather than accuracy because the data is imbalanced (~87% ham).

### Use it from your own code

```python
from predict import SpamDetector

detector = SpamDetector()          # loads models/spam_model.joblib
print(detector.predict("You have won £1000! Call now"))
# {'message': ..., 'label': 'SPAM', 'spam_probability': 0.99, 'confidence': 0.99}
```

---

## 📊 Results

| Model               | Accuracy | Precision | Recall | F1     |
|---------------------|----------|-----------|--------|--------|
| **Naive Bayes** ✅  | **0.9855** | **0.9677** | 0.9160 | **0.9412** |
| Linear SVM          | 0.9816   | 0.9308    | 0.9237 | 0.9272 |
| Logistic Regression | 0.9749   | 0.8777    | **0.9313** | 0.9037 |

*Test set: 1,034 messages (903 ham, 131 spam). Exact numbers may vary slightly with library versions.*

---

## 📸 Screenshots

### Project output
Training the models, then classifying sample messages (`python main.py train` and `python main.py demo`):

![Project output](project-output.png)

### Model results
Model comparison on the test set, and the confusion matrix of the best model:

![Model results](model-results.png)

---

## 📚 Dataset

**SMS Spam Collection** (Almeida & Hidalgo, UCI Machine Learning Repository), in the Kaggle `spam.csv` format: column `v1` = label (`ham`/`spam`), column `v2` = message text, encoded in latin-1.

To use your own data, provide a CSV with either `v1`/`v2` columns or `label`/`text` columns, then run:

```bash
python train_model.py --data your_data.csv
```

---

## ⚠️ Limitations

**SMS, not full emails.** The dataset contains short text messages. Real emails are longer...
