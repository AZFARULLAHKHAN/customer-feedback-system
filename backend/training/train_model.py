"""
Offline Machine Learning Training Pipeline
==========================================
Trains and compares three classical NLP classifiers on the Amazon Fine Food
Reviews dataset (Score and Text columns) using TF-IDF vectorization:
  1. Multinomial Naive Bayes
  2. Logistic Regression
  3. Linear Support Vector Machine (LinearSVC)

Rating-to-Sentiment Mapping:
  - Score 1, 2 -> Negative
  - Score 3    -> Neutral
  - Score 4, 5 -> Positive

Usage:
  python backend/training/train_model.py --dataset backend/data/Reviews.csv

Optional sampling for faster laptop training during demos:
  python backend/training/train_model.py --dataset backend/data/Reviews.csv --sample-size 50000
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

# Allow running directly as `python backend/training/train_model.py`
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.evaluate_model import (
    SENTIMENT_LABELS,
    evaluate_classifier,
    print_evaluation_summary,
    select_best_model,
)
from backend.training.preprocess import ensure_nltk_resources, preprocess_text


def score_to_sentiment(score: int) -> str:
    """Convert 1-5 star rating into three-class sentiment label."""
    if score in (1, 2):
        return "Negative"
    if score == 3:
        return "Neutral"
    if score in (4, 5):
        return "Positive"
    raise ValueError(f"Unsupported review score: {score}")


def load_dataset(
    dataset_path: Path,
    sample_size: int | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load and validate the Amazon Fine Food Reviews CSV dataset."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{dataset_path}'.\n"
            "Download the Amazon Fine Food Reviews dataset (Reviews.csv) from Kaggle:\n"
            "  https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews\n"
            f"and save it to: {dataset_path}"
        )

    print(f"[1/6] Loading dataset from: {dataset_path}")
    df = pd.read_csv(dataset_path, usecols=["Score", "Text"])

    # Basic data hygiene
    initial_rows = len(df)
    df = df.dropna(subset=["Score", "Text"]).copy()
    df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
    df = df[df["Score"].isin([1, 2, 3, 4, 5])].copy()
    df["Score"] = df["Score"].astype(int)
    df["Text"] = df["Text"].astype(str).str.strip()
    df = df[df["Text"].str.len() > 0].drop_duplicates(subset=["Text"]).copy()

    df["Sentiment"] = df["Score"].apply(score_to_sentiment)

    print(
        f"      Loaded {initial_rows:,} rows -> {len(df):,} clean unique reviews."
    )

    if sample_size is not None and sample_size < len(df):
        # Stratified subsample so class proportions match the full dataset
        df, _ = train_test_split(
            df,
            train_size=sample_size,
            stratify=df["Sentiment"],
            random_state=random_state,
        )
        df = df.reset_index(drop=True)
        print(f"      Applied stratified sampling -> {len(df):,} reviews.")

    return df


def build_candidate_models(random_state: int = 42) -> Dict[str, object]:
    """Return the three classical ML classifiers to train and compare."""
    return {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Linear SVM": LinearSVC(
            class_weight="balanced",
            random_state=random_state,
        ),
    }


def train_and_save(
    dataset_path: Path,
    output_dir: Path,
    sample_size: int | None = None,
    max_features: int = 25000,
    random_state: int = 42,
) -> Tuple[str, Dict[str, object]]:
    """Run the end-to-end training, evaluation, selection, and Joblib export pipeline."""
    ensure_nltk_resources()

    df = load_dataset(dataset_path, sample_size=sample_size, random_state=random_state)

    print("[2/6] Applying NLP preprocessing (HTML/URL cleaning, negation preservation, lemmatization)...")
    df["CleanedText"] = df["Text"].apply(preprocess_text)
    df = df[df["CleanedText"].str.len() > 0].copy()

    class_distribution = {
        label: int((df["Sentiment"] == label).sum()) for label in SENTIMENT_LABELS
    }
    print(f"      Class distribution: {class_distribution}")

    print("[3/6] Creating 80:20 stratified train-test split...")
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["CleanedText"],
        df["Sentiment"],
        test_size=0.20,
        stratify=df["Sentiment"],
        random_state=random_state,
    )

    print(f"[4/6] Fitting TF-IDF vectorizer (max_features={max_features}, ngrams=(1,2)) on training split...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        min_df=3,
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    print("[5/6] Training and evaluating Multinomial NB, Logistic Regression, and Linear SVM...")
    candidates = build_candidate_models(random_state=random_state)
    fitted_models = {}
    evaluations = []

    for name, model in candidates.items():
        print(f"      -> Fitting {name}...")
        model.fit(X_train_tfidf, y_train)
        fitted_models[name] = model
        metrics = evaluate_classifier(name, model, X_test_tfidf, y_test)
        evaluations.append(metrics)

    best_eval = select_best_model(evaluations)
    best_model_name = best_eval["model_name"]
    best_model = fitted_models[best_model_name]

    print_evaluation_summary(evaluations, best_model_name)

    print(f"[6/6] Saving best model ({best_model_name}) and TF-IDF vectorizer with Joblib...")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "sentiment_model.joblib"
    vectorizer_path = output_dir / "tfidf_vectorizer.joblib"
    metadata_path = output_dir / "model_metadata.json"

    joblib.dump(best_model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    metadata = {
        "best_model_name": best_model_name,
        "selection_criterion": "Macro F1-score (80:20 stratified test split)",
        "supports_confidence": best_eval["supports_confidence"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_file": dataset_path.name,
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train_text)),
        "test_samples": int(len(X_test_text)),
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "tfidf_config": {
            "ngram_range": [1, 2],
            "max_features": max_features,
            "min_df": 3,
            "sublinear_tf": True,
        },
        "class_distribution": class_distribution,
        "best_model_metrics": best_eval,
        "model_comparison": evaluations,
    }

    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print(f"\nSaved artifacts successfully:")
    print(f"  - Model:      {model_path}")
    print(f"  - Vectorizer: {vectorizer_path}")
    print(f"  - Metadata:   {metadata_path}")

    return best_model_name, metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train sentiment analysis models on Amazon Fine Food Reviews."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "backend" / "data" / "Reviews.csv",
        help="Path to Amazon Fine Food Reviews CSV file (default: backend/data/Reviews.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "backend" / "models",
        help="Directory to write Joblib artifacts and evaluation metadata.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional stratified sample size (e.g., 50000) for faster local training.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=25000,
        help="Maximum TF-IDF feature vocabulary size (default: 25000).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible train-test split and model training.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_save(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        sample_size=args.sample_size,
        max_features=args.max_features,
        random_state=args.random_state,
    )
