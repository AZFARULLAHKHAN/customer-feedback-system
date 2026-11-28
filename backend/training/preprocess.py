"""
Shared NLP Text Preprocessing Pipeline
======================================
Used identically during both offline model training (train_model.py) and
real-time inference (backend/app.py) so TF-IDF features stay 100% consistent.

Steps performed:
1. Unescape HTML entities & strip HTML tags (common in Amazon Fine Food Reviews)
2. Remove URLs and email addresses
3. Lowercase conversion
4. Expand common English negation contractions (e.g., "don't" -> "do not")
5. Remove punctuation and numeric noise
6. Tokenization
7. Stopword removal while preserving negation words ("not", "no", "never", etc.)
8. WordNet Lemmatization
"""

from __future__ import annotations

import html
import re
from typing import List, Set

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Negation words carry critical sentiment polarity and MUST NOT be stripped.
NEGATION_WORDS: Set[str] = {
    "no",
    "nor",
    "not",
    "never",
    "neither",
    "none",
    "nothing",
    "nowhere",
    "hardly",
    "barely",
    "scarcely",
    "without",
    "cannot",
    "against",
    "ain",
    "aren",
    "couldn",
    "didn",
    "doesn",
    "hadn",
    "hasn",
    "haven",
    "isn",
    "mightn",
    "mustn",
    "needn",
    "shan",
    "shouldn",
    "wasn",
    "weren",
    "won",
    "wouldn",
}

NEGATION_CONTRACTIONS = {
    r"\bcan't\b": "cannot",
    r"\bwon't\b": "will not",
    r"\bshan't\b": "shall not",
    r"\bdon't\b": "do not",
    r"\bdoesn't\b": "does not",
    r"\bdidn't\b": "did not",
    r"\bisn't\b": "is not",
    r"\baren't\b": "are not",
    r"\bwasn't\b": "was not",
    r"\bweren't\b": "were not",
    r"\bhaven't\b": "have not",
    r"\bhasn't\b": "has not",
    r"\bhadn't\b": "had not",
    r"\bcouldn't\b": "could not",
    r"\bwouldn't\b": "would not",
    r"\bshouldn't\b": "should not",
    r"\bmustn't\b": "must not",
    r"\bain't\b": "is not",
    r"\bn't\b": " not",
}

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
WHITESPACE_RE = re.compile(r"\s+")

_nltk_ready = False
_stop_words: Set[str] = set()
_lemmatizer: WordNetLemmatizer | None = None


def ensure_nltk_resources() -> None:
    """Download required NLTK corpora once if they are not already cached locally."""
    global _nltk_ready, _stop_words, _lemmatizer
    if _nltk_ready:
        return

    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)

    english_stops = set(stopwords.words("english"))
    _stop_words = english_stops.difference(NEGATION_WORDS)
    _lemmatizer = WordNetLemmatizer()
    _nltk_ready = True


def preprocess_tokens(text: str) -> List[str]:
    """
    Clean, tokenize, remove non-negation stopwords, and lemmatize raw review text.

    Args:
        text: Raw customer review string.

    Returns:
        List of normalized lemmatized tokens.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    ensure_nltk_resources()

    # 1. HTML unescaping and tag removal
    cleaned = html.unescape(text)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)

    # 2. URL and email removal
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = EMAIL_RE.sub(" ", cleaned)

    # 3. Lowercase conversion
    cleaned = cleaned.lower()

    # 4. Expand negation contractions before stripping punctuation
    for pattern, replacement in NEGATION_CONTRACTIONS.items():
        cleaned = re.sub(pattern, replacement, cleaned)

    # 5. Punctuation & numeric cleaning
    cleaned = NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()

    if not cleaned:
        return []

    # 6. Tokenization
    try:
        tokens = word_tokenize(cleaned)
    except LookupError:
        tokens = cleaned.split()

    # 7. Stopword removal (preserving negations) + 8. Lemmatization
    assert _lemmatizer is not None
    processed: List[str] = []
    for token in tokens:
        if len(token) < 2 and token not in NEGATION_WORDS:
            continue
        if token in _stop_words:
            continue
        lemma = _lemmatizer.lemmatize(token)
        processed.append(lemma)

    return processed


def preprocess_text(text: str) -> str:
    """Return a whitespace-joined normalized string ready for TF-IDF vectorization."""
    return " ".join(preprocess_tokens(text))
