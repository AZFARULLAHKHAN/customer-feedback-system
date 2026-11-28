"""
Model Evaluation & Comparison Module
====================================
Computes transparent, reproducible classification metrics for all candidate
three-class sentiment models (Negative, Neutral, Positive).
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

SENTIMENT_LABELS: List[str] = ["Negative", "Neutral", "Positive"]


def evaluate_classifier(
    model_name: str,
    model: Any,
    X_test: Any,
    y_test: Any,
) -> Dict[str, Any]:
    """
    Evaluate a trained scikit-learn classifier on the held-out test set.

    Returns a JSON-serializable dictionary containing real measured metrics:
    - accuracy
    - precision_macro / precision_weighted
    - recall_macro / recall_weighted
    - macro_f1 / weighted_f1
    - confusion_matrix (ordered as Negative, Neutral, Positive)
    - classification_report (per-class precision, recall, f1-score, support)
    - supports_confidence (True only if the estimator implements predict_proba)
    """
    y_pred = model.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    prec_weighted = float(
        precision_score(y_test, y_pred, average="weighted", zero_division=0)
    )
    rec_weighted = float(
        recall_score(y_test, y_pred, average="weighted", zero_division=0)
    )
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=SENTIMENT_LABELS)
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=SENTIMENT_LABELS,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        labels=SENTIMENT_LABELS,
        zero_division=0,
    )

    supports_confidence = bool(hasattr(model, "predict_proba") and callable(model.predict_proba))

    return {
        "model_name": model_name,
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "macro_f1": round(f1_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_weighted": round(rec_weighted, 4),
        "weighted_f1": round(f1_weighted, 4),
        "labels": SENTIMENT_LABELS,
        "confusion_matrix": cm.astype(int).tolist(),
        "classification_report": _clean_report_dict(report_dict),
        "classification_report_text": report_text,
        "supports_confidence": supports_confidence,
        "test_samples": int(len(y_test)),
    }


def _clean_report_dict(report: Dict[str, Any]) -> Dict[str, Any]:
    """Round floating-point values in sklearn's classification_report dictionary."""
    cleaned: Dict[str, Any] = {}
    for key, value in report.items():
        if isinstance(value, dict):
            cleaned[key] = {
                metric: (int(val) if metric == "support" else round(float(val), 4))
                for metric, val in value.items()
            }
        else:
            cleaned[key] = round(float(value), 4)
    return cleaned


def select_best_model(evaluations: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Select the best performing model strictly based on actual Macro F1-score
    (appropriate for class-imbalanced customer review datasets like Amazon Fine Food Reviews),
    breaking ties with Accuracy.
    """
    if not evaluations:
        raise ValueError("Cannot select a best model from an empty evaluation list.")

    return max(
        evaluations,
        key=lambda item: (item["macro_f1"], item["accuracy"]),
    )


def print_evaluation_summary(evaluations: List[Dict[str, Any]], best_model_name: str) -> None:
    """Print a clean, readable comparison table and per-model classification reports."""
    print("\n" + "=" * 78)
    print("MODEL COMPARISON SUMMARY (80:20 Stratified Test Split)")
    print("=" * 78)
    header = (
        f"{'Model':<26} {'Accuracy':>9} {'Precision':>10} "
        f"{'Recall':>9} {'Macro F1':>10} {'Proba?':>8}"
    )
    print(header)
    print("-" * 78)

    for ev in evaluations:
        marker = " *BEST" if ev["model_name"] == best_model_name else ""
        print(
            f"{ev['model_name'] + marker:<26} "
            f"{ev['accuracy']:>9.4f} "
            f"{ev['precision_macro']:>10.4f} "
            f"{ev['recall_macro']:>9.4f} "
            f"{ev['macro_f1']:>10.4f} "
            f"{('Yes' if ev['supports_confidence'] else 'No'):>8}"
        )

    print("=" * 78)
    for ev in evaluations:
        print(f"\n--- {ev['model_name']} ---")
        print(ev["classification_report_text"])
        cm = np.array(ev["confusion_matrix"])
        print("Confusion Matrix (rows=Actual, cols=Predicted) [Negative, Neutral, Positive]:")
        print(cm)
