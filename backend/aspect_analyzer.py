"""
Aspect & Complaint Extraction Helper
====================================
Identifies business aspects mentioned in customer reviews using transparent,
auditable keyword lexicons (Product Quality, Delivery, Packaging, Price,
Customer Service) and maps negative reviews to actionable complaint categories.

Note: Aspect tagging only identifies topics mentioned in the review text;
overall sentiment classification is ALWAYS performed by the trained ML model.
"""

from __future__ import annotations

import re
from typing import Dict, List

ASPECT_KEYWORDS: Dict[str, List[str]] = {
    "Product Quality": [
        "quality",
        "taste",
        "flavor",
        "flavour",
        "fresh",
        "stale",
        "spoiled",
        "expired",
        "rotten",
        "broken",
        "defective",
        "damaged",
        "texture",
        "smell",
        "aroma",
        "ingredient",
        "ingredients",
        "delicious",
        "awful",
        "horrible",
        "soggy",
        "burnt",
        "mold",
        "mould",
        "durable",
        "cheaply",
        "authentic",
        "bland",
    ],
    "Delivery": [
        "delivery",
        "shipping",
        "shipped",
        "arrived",
        "arrive",
        "late",
        "delayed",
        "delay",
        "fast",
        "quick",
        "prompt",
        "courier",
        "carrier",
        "tracking",
        "dispatch",
        "transit",
        "overnight",
        "weeks",
        "never arrived",
        "missing item",
        "wrong item",
    ],
    "Packaging": [
        "packaging",
        "package",
        "packaged",
        "box",
        "bag",
        "seal",
        "sealed",
        "unsealed",
        "leak",
        "leaking",
        "leaked",
        "crushed",
        "dented",
        "torn",
        "ripped",
        "broken seal",
        "jar",
        "bottle",
        "wrapper",
        "wrap",
        "container",
        "melted",
        "spilled",
    ],
    "Price": [
        "price",
        "priced",
        "pricing",
        "expensive",
        "overpriced",
        "cheap",
        "affordable",
        "value",
        "worth",
        "cost",
        "costly",
        "money",
        "deal",
        "bargain",
        "discount",
        "budget",
        "ripoff",
        "rip off",
        "waste of money",
    ],
    "Customer Service": [
        "customer service",
        "support",
        "seller",
        "vendor",
        "refund",
        "return",
        "replacement",
        "response",
        "responsive",
        "rude",
        "helpful",
        "unhelpful",
        "representative",
        "agent",
        "warranty",
        "email",
        "contacted",
        "communication",
        "resolved",
        "ignored",
    ],
}

COMPLAINT_PATTERNS: Dict[str, List[str]] = {
    "Damaged or Poor Packaging": [
        "crushed",
        "dented",
        "leaked",
        "leaking",
        "broken seal",
        "unsealed",
        "torn",
        "ripped",
        "spilled",
        "melted",
        "damaged box",
        "poor packaging",
    ],
    "Stale, Expired, or Defective Product": [
        "stale",
        "expired",
        "spoiled",
        "rotten",
        "mold",
        "mould",
        "defective",
        "broken",
        "bad taste",
        "awful",
        "burnt",
        "soggy",
        "rancid",
    ],
    "Late or Missing Delivery": [
        "late",
        "delayed",
        "delay",
        "never arrived",
        "lost",
        "wrong item",
        "missing",
        "slow shipping",
        "took weeks",
    ],
    "Overpriced / Poor Value": [
        "overpriced",
        "too expensive",
        "not worth",
        "waste of money",
        "rip off",
        "ripoff",
        "way too much",
    ],
    "Unresponsive Support or Refund Issue": [
        "no refund",
        "refused refund",
        "rude",
        "unhelpful",
        "ignored",
        "no response",
        "terrible service",
        "bad customer service",
        "never replied",
    ],
}


def _contains_term(text_lower: str, term: str) -> bool:
    pattern = r"\b" + re.escape(term) + r"\b"
    return bool(re.search(pattern, text_lower))


def extract_aspects(review_text: str) -> List[str]:
    """Return sorted list of business aspects explicitly mentioned in the review."""
    if not review_text:
        return []

    lowered = review_text.lower()
    matched: List[str] = []
    for aspect, keywords in ASPECT_KEYWORDS.items():
        if any(_contains_term(lowered, kw) for kw in keywords):
            matched.append(aspect)

    return matched


def extract_complaints(review_text: str, sentiment: str, aspects: List[str]) -> List[str]:
    """
    Identify specific complaint themes when a review is predicted as Negative
    (or mentions explicit defect patterns in Neutral feedback).
    """
    if sentiment == "Positive":
        return []

    lowered = review_text.lower()
    complaints: List[str] = []
    for category, patterns in COMPLAINT_PATTERNS.items():
        if any(_contains_term(lowered, term) for term in patterns):
            complaints.append(category)

    # For negative reviews without a narrow phrase match, fall back to mentioned aspects
    if not complaints and sentiment == "Negative":
        if aspects:
            complaints = [f"{aspect} Issue" for aspect in aspects]
        else:
            complaints = ["General Product Dissatisfaction"]

    return complaints
