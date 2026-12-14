# Email Spam Detection

An educational machine-learning project that classifies a text message as **spam** or **ham** (legitimate). It uses TF-IDF text features and a Multinomial Naive Bayes classifier in a scikit-learn pipeline.

## Project contents

- `spam.csv` — small, illustrative starter dataset included so the project can run immediately.
- `train_model.py` — loads the CSV, splits data into training and test sets, trains the model, prints evaluation metrics, and saves the model.
- `predict.py` — loads the trained model and predicts a message entered by the user.
- `main.py` — simple menu to run training or prediction.
- `Email_Spam_Detection.ipynb` — notebook for exploration, training and evaluation.
- `requirements.txt` — Python dependencies.
- `screenshots/` — add your own screenshots after running the project.

## Important dataset and assessment note

The included CSV is a **small illustrative demo dataset**, not a representative research dataset. Its metrics are only for demonstrating the workflow and must not be presented as evidence of real-world performance. For an MSc assessment, obtain a suitable, properly licensed, larger public email/SMS spam dataset, document its source and licence, replace or supplement `spam.csv`, rerun the experiments, and report the actual results. This project does not claim any pre-measured accuracy.

## Setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train and evaluate

```bash
python train_model.py
```

The script prints accuracy, precision, recall, F1-score and a confusion matrix based on the current CSV and fixed 75/25 stratified split. It saves the trained pipeline under `models/`. The model file is ignored by Git; regenerate it by running the training script.

## Predict a message

```bash
python predict.py
```

Or run the menu:

```bash
python main.py
```

## Notebook

Start Jupyter:

```bash
jupyter notebook
```

Open `Email_Spam_Detection.ipynb` and run the cells from top to bottom.

## Methodology

1. Read and validate the labelled text dataset.
2. Split into train and test sets using stratification.
3. Convert text to TF-IDF features (unigrams and bigrams).
4. Train a Multinomial Naive Bayes classifier.
5. Evaluate on the held-out test split using standard classification metrics.
6. Save the complete vectorizer/classifier pipeline for prediction.

## Limitations and future work

- The starter dataset is tiny and synthetic/illustrative; it cannot support generalisation claims.
- The baseline uses one model. Compare Logistic Regression, Linear SVM and Naive Bayes on a larger dataset for a stronger study.
- Consider cross-validation, class imbalance analysis, error analysis, explainability, and testing on a separate external dataset.
- Do not use this educational model as the sole basis for filtering important or sensitive emails.

## Author

Add your name, programme, institution and project date here before submitting.
