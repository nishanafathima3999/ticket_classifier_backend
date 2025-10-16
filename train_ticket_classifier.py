# train_ticket_classifier.py
import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

# ensure folders exist
os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# load and preprocess
df = pd.read_csv("data/raw/tickets.csv")
df["text_clean"] = df["text"].apply(clean_text)
df.to_csv("data/processed/train.csv", index=False)
print("✅ Preprocessed saved to data/processed/train.csv")

# prepare data
X = df["text_clean"]
y = df["label"]

# if only one class or too few rows, skip split -> handle safely
if len(df["label"].unique()) == 1 or len(df) < 5:
    print("Not enough data to split. Exiting.")
    exit(0)

# if dataset small or too few samples per class, skip stratify
if len(df["label"].unique()) > 3 and len(df) < 30:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

# train pipeline
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=500)
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)
print("✅ Model trained — classification report:\n")
print(classification_report(y_test, y_pred, zero_division=0))


# save artifacts
joblib.dump((vectorizer, model), "models/ticket_classifier.joblib")
print("🎯 Saved model to models/ticket_classifier.joblib")
