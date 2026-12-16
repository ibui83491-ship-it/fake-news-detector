import re
import string
import json
from pathlib import Path
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "model" / "model.pkl"
METRICS_PATH = BASE_DIR / "model" / "model_metrics.json"


def preprocess_text(text: str) -> str:
    """Lowercase text, remove punctuation, remove stopwords."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    tokens = [word for word in text.split() if word not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)


def load_dataset() -> pd.DataFrame:
    fake_path = DATASET_DIR / "Fake.csv"
    true_path = DATASET_DIR / "True.csv"

    if not fake_path.exists() or not true_path.exists():
        raise FileNotFoundError(
            "Dataset files not found. Place Fake.csv and True.csv inside dataset/."
        )

    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    fake_df["label"] = 0  # FAKE
    true_df["label"] = 1  # REAL

    for df in (fake_df, true_df):
        df["title"] = df.get("title", "").fillna("")
        df["text"] = df.get("text", "").fillna("")
        df["content"] = (df["title"] + " " + df["text"]).str.strip()

    merged_df = pd.concat([fake_df[["content", "label"]], true_df[["content", "label"]]], ignore_index=True)
    merged_df = merged_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    merged_df["clean_content"] = merged_df["content"].apply(preprocess_text)
    merged_df = merged_df[merged_df["clean_content"].str.len() > 0].reset_index(drop=True)
    return merged_df


def train():
    print("Loading dataset...")
    df = load_dataset()
    print(f"Total samples: {len(df)}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_content"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    vectorizer = TfidfVectorizer(
        max_df=0.9,
        min_df=2,
        ngram_range=(1, 2),
        sublinear_tf=True,
        strip_accents="unicode",
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=2000, random_state=42, C=4.0)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"Validation Accuracy: {acc:.4f}")
    print(f"Macro F1 Score: {macro_f1:.4f}")
    report = classification_report(y_test, y_pred, target_names=["FAKE", "REAL"], output_dict=True)
    print(classification_report(y_test, y_pred, target_names=["FAKE", "REAL"]))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "model": model,
            "metadata": {
                "algorithm": "LogisticRegression",
                "vectorizer": "TfidfVectorizer",
                "train_samples": int(len(X_train)),
                "test_samples": int(len(X_test)),
                "validation_accuracy": float(acc),
                "macro_f1": float(macro_f1),
                "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "preprocessing": "lowercase + remove urls + remove punctuation + remove digits + remove english stopwords",
                "feature_settings": {
                    "max_df": 0.9,
                    "min_df": 2,
                    "ngram_range": [1, 2],
                    "sublinear_tf": True,
                    "strip_accents": "unicode",
                },
                "model_settings": {
                    "max_iter": 2000,
                    "C": 4.0,
                },
                "labels": {"0": "FAKE", "1": "REAL"},
            },
        },
        MODEL_PATH,
    )

    metrics_payload = {
        "validation_accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "classification_report": report,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")


if __name__ == "__main__":
    train()
