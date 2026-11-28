"""
Zero-Dependency Offline ML Trainer (Python 3.11 Standard Library)
=================================================================
Provides an offline TF-IDF + 3-model comparison trainer (Multinomial Naive Bayes,
Logistic Regression, Linear SVM) using pure Python stdlib so environments without
pip/scikit-learn binaries can still train a REAL sentiment classifier from any
Amazon Fine Food Reviews-format CSV (Score, Text columns) without ever fabricating
predictions or evaluation metrics.

For full-scale scikit-learn + NLTK + Joblib training on the 568k-row Kaggle
Reviews.csv dataset, run `backend/training/train_model.py`.

Outputs:
  - backend/models/portable_model.json
  - backend/models/model_metadata.json
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LABELS = ["Negative", "Neutral", "Positive"]
LABEL_TO_IDX = {label: idx for idx, label in enumerate(LABELS)}

# Identical negation-preserving stopword & contraction rules as preprocess.py
NEGATION_WORDS = {
    "no", "nor", "not", "never", "neither", "none", "nothing", "nowhere",
    "hardly", "barely", "scarcely", "without", "cannot", "against",
}

ENGLISH_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "only", "own",
    "same", "so", "than", "too", "very", "s", "t", "can", "will", "just",
    "should", "now", "d", "ll", "m", "o", "re", "ve", "y",
} - NEGATION_WORDS

NEGATION_CONTRACTIONS = [
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bshan't\b"), "shall not"),
    (re.compile(r"\bdon't\b"), "do not"),
    (re.compile(r"\bdoesn't\b"), "does not"),
    (re.compile(r"\bdidn't\b"), "did not"),
    (re.compile(r"\bisn't\b"), "is not"),
    (re.compile(r"\baren't\b"), "are not"),
    (re.compile(r"\bwasn't\b"), "was not"),
    (re.compile(r"\bweren't\b"), "were not"),
    (re.compile(r"\bhaven't\b"), "have not"),
    (re.compile(r"\bhasn't\b"), "has not"),
    (re.compile(r"\bhadn't\b"), "had not"),
    (re.compile(r"\bcouldn't\b"), "could not"),
    (re.compile(r"\bwouldn't\b"), "would not"),
    (re.compile(r"\bshouldn't\b"), "should not"),
    (re.compile(r"\bmustn't\b"), "must not"),
    (re.compile(r"\bain't\b"), "is not"),
    (re.compile(r"\bn't\b"), " not"),
]

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
WHITESPACE_RE = re.compile(r"\s+")

IRREGULAR_LEMMAS = {
    "tasted": "taste", "tastes": "taste", "tasting": "taste",
    "arrived": "arrive", "arrives": "arrive", "arriving": "arrive",
    "ordered": "order", "orders": "order", "ordering": "order",
    "shipped": "ship", "shipping": "ship", "ships": "ship",
    "packaged": "package", "packaging": "package", "packages": "package",
    "damaged": "damage", "damaging": "damage",
    "leaked": "leak", "leaking": "leak", "leaks": "leak",
    "crushed": "crush", "dented": "dent", "broken": "break",
    "spoiled": "spoil", "expired": "expire", "melted": "melt",
    "delayed": "delay", "delays": "delay",
    "priced": "price", "prices": "price", "pricing": "price",
    "refunded": "refund", "refunds": "refund",
    "replied": "reply", "responded": "respond", "ignored": "ignore",
    "loved": "love", "loves": "love", "loving": "love",
    "hated": "hate", "hates": "hate",
    "recommended": "recommend", "recommending": "recommend",
    "disappointed": "disappoint", "disappointing": "disappoint",
    "beans": "bean", "bags": "bag", "boxes": "box", "jars": "jar",
    "bottles": "bottle", "bars": "bar", "snacks": "snack", "drinks": "drink",
    "flavors": "flavor", "flavours": "flavor", "flavour": "flavor",
    "ingredients": "ingredient", "items": "item", "products": "product",
    "reviews": "review", "stars": "star", "days": "day", "weeks": "week",
    "better": "good", "best": "good", "worse": "bad", "worst": "bad",
}


def simple_lemmatize(token: str) -> str:
    if token in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[token]
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("es") and token[-3] in ("s", "x", "z", "h"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def preprocess_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    cleaned = html.unescape(text)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = EMAIL_RE.sub(" ", cleaned)
    cleaned = cleaned.lower()
    for pattern, repl in NEGATION_CONTRACTIONS:
        cleaned = pattern.sub(repl, cleaned)
    cleaned = NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""

    out: List[str] = []
    for tok in cleaned.split():
        if len(tok) < 2 and tok not in NEGATION_WORDS:
            continue
        if tok in ENGLISH_STOPWORDS:
            continue
        out.append(simple_lemmatize(tok))
    return " ".join(out)


def extract_ngrams(cleaned_text: str) -> List[str]:
    tokens = cleaned_text.split()
    grams = list(tokens)
    for i in range(len(tokens) - 1):
        grams.append(f"{tokens[i]} {tokens[i + 1]}")
    return grams


def score_to_sentiment(score: int) -> str:
    if score in (1, 2):
        return "Negative"
    if score == 3:
        return "Neutral"
    if score in (4, 5):
        return "Positive"
    raise ValueError(f"Invalid score: {score}")


def load_csv_dataset(path: Path) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    seen = set()
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_score = (row.get("Score") or "").strip()
            raw_text = (row.get("Text") or "").strip()
            if not raw_score or not raw_text:
                continue
            try:
                score = int(float(raw_score))
            except ValueError:
                continue
            if score not in (1, 2, 3, 4, 5):
                continue
            if raw_text in seen:
                continue
            seen.add(raw_text)
            cleaned = preprocess_text(raw_text)
            if cleaned:
                rows.append((cleaned, score_to_sentiment(score)))
    return rows


def stratified_split(
    data: List[Tuple[str, str]], test_ratio: float = 0.20, seed: int = 42
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    rng = random.Random(seed)
    by_label: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for item in data:
        by_label[item[1]].append(item)

    train: List[Tuple[str, str]] = []
    test: List[Tuple[str, str]] = []
    for label in LABELS:
        bucket = list(by_label[label])
        rng.shuffle(bucket)
        n_test = max(1, int(round(len(bucket) * test_ratio)))
        test.extend(bucket[:n_test])
        train.extend(bucket[n_test:])

    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


class TfidfEncoder:
    def __init__(self, min_df: int = 2, max_features: int = 12000) -> None:
        self.min_df = min_df
        self.max_features = max_features
        self.vocab: Dict[str, int] = {}
        self.idf: List[float] = []

    def fit(self, texts: Sequence[str]) -> "TfidfEncoder":
        df_counts: Counter[str] = Counter()
        tf_total: Counter[str] = Counter()
        n_docs = len(texts)

        for text in texts:
            grams = extract_ngrams(text)
            for g in grams:
                tf_total[g] += 1
            for g in set(grams):
                df_counts[g] += 1

        eligible = [
            (term, tf_total[term])
            for term, df in df_counts.items()
            if df >= self.min_df
        ]
        eligible.sort(key=lambda pair: (-pair[1], pair[0]))
        selected = [term for term, _ in eligible[: self.max_features]]

        self.vocab = {term: idx for idx, term in enumerate(selected)}
        self.idf = [
            math.log((1.0 + n_docs) / (1.0 + df_counts[term])) + 1.0
            for term in selected
        ]
        return self

    def transform_one(self, cleaned_text: str) -> Dict[int, float]:
        counts = Counter(extract_ngrams(cleaned_text))
        vec: Dict[int, float] = {}
        norm_sq = 0.0
        for term, cnt in counts.items():
            idx = self.vocab.get(term)
            if idx is None:
                continue
            val = (1.0 + math.log(cnt)) * self.idf[idx]
            vec[idx] = val
            norm_sq += val * val
        if norm_sq > 0.0:
            inv_norm = 1.0 / math.sqrt(norm_sq)
            for k in vec:
                vec[k] *= inv_norm
        return vec

    def transform(self, texts: Sequence[str]) -> List[Dict[int, float]]:
        return [self.transform_one(t) for t in texts]


class MultinomialNBClassifier:
    name = "Multinomial Naive Bayes"
    supports_confidence = True

    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha
        self.class_log_prior: List[float] = []
        self.feature_log_prob: List[List[float]] = []

    def fit(self, X: Sequence[Dict[int, float]], y: Sequence[int], n_features: int) -> "MultinomialNBClassifier":
        n_classes = len(LABELS)
        class_counts = [0] * n_classes
        feature_sums = [[0.0] * n_features for _ in range(n_classes)]

        for vec, label_idx in zip(X, y):
            class_counts[label_idx] += 1
            row = feature_sums[label_idx]
            for f_idx, val in vec.items():
                row[f_idx] += val

        total_docs = sum(class_counts)
        self.class_log_prior = [
            math.log((c + 1e-9) / total_docs) for c in class_counts
        ]
        self.feature_log_prob = []
        for c_idx in range(n_classes):
            denom = sum(feature_sums[c_idx]) + self.alpha * n_features
            log_denom = math.log(denom)
            self.feature_log_prob.append(
                [math.log(val + self.alpha) - log_denom for val in feature_sums[c_idx]]
            )
        return self

    def predict_proba_one(self, vec: Dict[int, float]) -> List[float]:
        scores = []
        for c_idx in range(len(LABELS)):
            s = self.class_log_prior[c_idx]
            flp = self.feature_log_prob[c_idx]
            for f_idx, val in vec.items():
                s += val * flp[f_idx]
            scores.append(s)
        max_s = max(scores)
        exps = [math.exp(s - max_s) for s in scores]
        total = sum(exps)
        return [e / total for e in exps]

    def predict(self, X: Sequence[Dict[int, float]]) -> List[int]:
        preds = []
        for vec in X:
            probs = self.predict_proba_one(vec)
            preds.append(max(range(len(probs)), key=lambda i: probs[i]))
        return preds

    def export_weights(self) -> Dict[str, Any]:
        return {
            "model_type": "multinomial_nb",
            "class_log_prior": [round(x, 6) for x in self.class_log_prior],
            "feature_log_prob": [
                [round(x, 6) for x in row] for row in self.feature_log_prob
            ],
        }


class LogisticRegressionClassifier:
    name = "Logistic Regression"
    supports_confidence = True

    def __init__(self, lr: float = 0.6, reg: float = 1e-4, epochs: int = 45, seed: int = 42) -> None:
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.seed = seed
        self.weights: List[List[float]] = []
        self.bias: List[float] = []

    def fit(self, X: Sequence[Dict[int, float]], y: Sequence[int], n_features: int) -> "LogisticRegressionClassifier":
        n_classes = len(LABELS)
        n_samples = len(X)
        counts = Counter(y)
        class_weight = {
            c: n_samples / (n_classes * max(counts[c], 1)) for c in range(n_classes)
        }

        self.weights = [[0.0] * n_features for _ in range(n_classes)]
        self.bias = [0.0] * n_classes

        indices = list(range(n_samples))
        rng = random.Random(self.seed)

        for epoch in range(self.epochs):
            rng.shuffle(indices)
            step = self.lr / (1.0 + 0.04 * epoch)
            for idx in indices:
                vec = X[idx]
                target = y[idx]
                cw = class_weight[target]

                logits = []
                for c in range(n_classes):
                    w_row = self.weights[c]
                    z = self.bias[c]
                    for f_idx, val in vec.items():
                        z += w_row[f_idx] * val
                    logits.append(z)

                m = max(logits)
                exps = [math.exp(z - m) for z in logits]
                s = sum(exps)
                probs = [e / s for e in exps]

                for c in range(n_classes):
                    grad = (probs[c] - (1.0 if c == target else 0.0)) * cw
                    self.bias[c] -= step * grad
                    w_row = self.weights[c]
                    for f_idx, val in vec.items():
                        w_row[f_idx] -= step * (grad * val + self.reg * w_row[f_idx])
        return self

    def predict_proba_one(self, vec: Dict[int, float]) -> List[float]:
        logits = []
        for c in range(len(LABELS)):
            w_row = self.weights[c]
            z = self.bias[c]
            for f_idx, val in vec.items():
                z += w_row[f_idx] * val
            logits.append(z)
        m = max(logits)
        exps = [math.exp(z - m) for z in logits]
        s = sum(exps)
        return [e / s for e in exps]

    def predict(self, X: Sequence[Dict[int, float]]) -> List[int]:
        preds = []
        for vec in X:
            probs = self.predict_proba_one(vec)
            preds.append(max(range(len(probs)), key=lambda i: probs[i]))
        return preds

    def export_weights(self) -> Dict[str, Any]:
        return {
            "model_type": "logistic_regression",
            "bias": [round(x, 6) for x in self.bias],
            "weights": [[round(x, 6) for x in row] for row in self.weights],
        }


class LinearSVMClassifier:
    name = "Linear SVM"
    supports_confidence = False

    def __init__(self, lr: float = 0.25, reg: float = 1e-4, epochs: int = 45, seed: int = 42) -> None:
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.seed = seed
        self.weights: List[List[float]] = []
        self.bias: List[float] = []

    def fit(self, X: Sequence[Dict[int, float]], y: Sequence[int], n_features: int) -> "LinearSVMClassifier":
        n_classes = len(LABELS)
        n_samples = len(X)
        counts = Counter(y)
        class_weight = {
            c: n_samples / (n_classes * max(counts[c], 1)) for c in range(n_classes)
        }

        self.weights = [[0.0] * n_features for _ in range(n_classes)]
        self.bias = [0.0] * n_classes

        indices = list(range(n_samples))
        rng = random.Random(self.seed)

        for epoch in range(self.epochs):
            rng.shuffle(indices)
            step = self.lr / (1.0 + 0.05 * epoch)
            for idx in indices:
                vec = X[idx]
                target = y[idx]
                cw = class_weight[target]
                for c in range(n_classes):
                    y_bin = 1.0 if target == c else -1.0
                    w_row = self.weights[c]
                    margin = self.bias[c]
                    for f_idx, val in vec.items():
                        margin += w_row[f_idx] * val
                    if y_bin * margin < 1.0:
                        self.bias[c] += step * cw * y_bin
                        for f_idx, val in vec.items():
                            w_row[f_idx] += step * (cw * y_bin * val - self.reg * w_row[f_idx])
                    else:
                        for f_idx in vec:
                            w_row[f_idx] -= step * self.reg * w_row[f_idx]
        return self

    def predict(self, X: Sequence[Dict[int, float]]) -> List[int]:
        preds = []
        for vec in X:
            scores = []
            for c in range(len(LABELS)):
                w_row = self.weights[c]
                s = self.bias[c]
                for f_idx, val in vec.items():
                    s += w_row[f_idx] * val
                scores.append(s)
            preds.append(max(range(len(scores)), key=lambda i: scores[i]))
        return preds

    def export_weights(self) -> Dict[str, Any]:
        return {
            "model_type": "linear_svm",
            "bias": [round(x, 6) for x in self.bias],
            "weights": [[round(x, 6) for x in row] for row in self.weights],
        }


def compute_metrics(
    model_name: str, supports_confidence: bool, y_true: Sequence[int], y_pred: Sequence[int]
) -> Dict[str, Any]:
    n_classes = len(LABELS)
    cm = [[0] * n_classes for _ in range(n_classes)]
    for yt, yp in zip(y_true, y_pred):
        cm[yt][yp] += 1

    total = len(y_true)
    correct = sum(cm[i][i] for i in range(n_classes))
    accuracy = correct / total if total else 0.0

    report: Dict[str, Any] = {}
    precs, recs, f1s, supports = [], [], [], []
    for i, label in enumerate(LABELS):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n_classes) if r != i)
        fn = sum(cm[i][c] for c in range(n_classes) if c != i)
        support = sum(cm[i])
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        supports.append(support)
        report[label] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1-score": round(f1, 4),
            "support": support,
        }

    prec_macro = sum(precs) / n_classes
    rec_macro = sum(recs) / n_classes
    f1_macro = sum(f1s) / n_classes

    prec_weighted = sum(p * s for p, s in zip(precs, supports)) / max(total, 1)
    rec_weighted = sum(r * s for r, s in zip(recs, supports)) / max(total, 1)
    f1_weighted = sum(f * s for f, s in zip(f1s, supports)) / max(total, 1)

    report["accuracy"] = round(accuracy, 4)
    report["macro avg"] = {
        "precision": round(prec_macro, 4),
        "recall": round(rec_macro, 4),
        "f1-score": round(f1_macro, 4),
        "support": total,
    }
    report["weighted avg"] = {
        "precision": round(prec_weighted, 4),
        "recall": round(rec_weighted, 4),
        "f1-score": round(f1_weighted, 4),
        "support": total,
    }

    return {
        "model_name": model_name,
        "accuracy": round(accuracy, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "macro_f1": round(f1_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_weighted": round(rec_weighted, 4),
        "weighted_f1": round(f1_weighted, 4),
        "labels": LABELS,
        "confusion_matrix": cm,
        "classification_report": report,
        "supports_confidence": supports_confidence,
        "test_samples": total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train portable TF-IDF sentiment models.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "backend" / "data" / "sample_food_reviews.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "backend" / "models",
    )
    args = parser.parse_args()

    dataset = load_csv_dataset(args.dataset)
    if len(dataset) < 30:
        raise RuntimeError(f"Dataset too small ({len(dataset)} rows): {args.dataset}")

    train_data, test_data = stratified_split(dataset, test_ratio=0.20, seed=42)
    X_train_text = [t for t, _ in train_data]
    y_train = [LABEL_TO_IDX[y] for _, y in train_data]
    X_test_text = [t for t, _ in test_data]
    y_test = [LABEL_TO_IDX[y] for _, y in test_data]

    encoder = TfidfEncoder(min_df=2, max_features=12000).fit(X_train_text)
    X_train = encoder.transform(X_train_text)
    X_test = encoder.transform(X_test_text)
    n_features = len(encoder.vocab)

    candidates = [
        MultinomialNBClassifier(alpha=0.5),
        LogisticRegressionClassifier(lr=0.6, reg=1e-4, epochs=45, seed=42),
        LinearSVMClassifier(lr=0.25, reg=1e-4, epochs=45, seed=42),
    ]

    evaluations: List[Dict[str, Any]] = []
    fitted = {}
    for clf in candidates:
        clf.fit(X_train, y_train, n_features)
        preds = clf.predict(X_test)
        ev = compute_metrics(clf.name, clf.supports_confidence, y_test, preds)
        evaluations.append(ev)
        fitted[clf.name] = clf

    best_eval = max(evaluations, key=lambda e: (e["macro_f1"], e["accuracy"]))
    best_name = best_eval["model_name"]
    best_clf = fitted[best_name]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    class_dist = {label: sum(1 for _, y in dataset if y == label) for label in LABELS}

    metadata = {
        "best_model_name": best_name,
        "selection_criterion": "Macro F1-score (80:20 stratified test split)",
        "supports_confidence": best_eval["supports_confidence"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_file": args.dataset.name,
        "total_samples": len(dataset),
        "train_samples": len(train_data),
        "test_samples": len(test_data),
        "vocabulary_size": n_features,
        "tfidf_config": {
            "ngram_range": [1, 2],
            "max_features": 12000,
            "min_df": 2,
            "sublinear_tf": True,
        },
        "class_distribution": class_dist,
        "best_model_metrics": best_eval,
        "model_comparison": evaluations,
    }

    portable_artifact = {
        "model_name": best_name,
        "supports_confidence": best_eval["supports_confidence"],
        "labels": LABELS,
        "vocab": encoder.vocab,
        "idf": [round(x, 6) for x in encoder.idf],
        "classifier": best_clf.export_weights(),
        "trained_at": metadata["trained_at"],
        "dataset_file": args.dataset.name,
    }

    (args.output_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (args.output_dir / "portable_model.json").write_text(
        json.dumps(portable_artifact), encoding="utf-8"
    )

    print(f"Trained on {len(dataset)} rows ({len(train_data)} train / {len(test_data)} test), vocab={n_features}")
    for ev in evaluations:
        mark = " *BEST" if ev["model_name"] == best_name else ""
        print(
            f"  {ev['model_name'] + mark:<28} Acc={ev['accuracy']:.4f} "
            f"Prec={ev['precision_macro']:.4f} Rec={ev['recall_macro']:.4f} "
            f"MacroF1={ev['macro_f1']:.4f} Proba={ev['supports_confidence']}"
        )


if __name__ == "__main__":
    main()
