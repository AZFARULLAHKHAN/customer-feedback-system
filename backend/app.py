"""
Flask REST API Server — AI-Powered Customer Feedback Intelligence System
========================================================================
Endpoints:
  GET  /api/health          -> Server, database, ML model, and Gemini status
  POST /api/analyze         -> Analyze a single customer review via trained ML model
  POST /api/analyze-bulk    -> Validate & analyze an uploaded CSV of reviews
  GET  /api/dashboard       -> Real SQLite analytics for dashboard charts & KPIs
  GET  /api/insights        -> Common feedback, complaints, and aspect insights
  GET  /api/reviews         -> Query stored analyzed reviews
  POST /api/generate-report -> Generate executive summary & recommendations via Gemini API
  GET  /api/sample-csv      -> Download a clean CSV template for bulk upload testing
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request
from flask_cors import CORS

# Ensure project root is on sys.path so `backend.*` imports always resolve
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from backend.aspect_analyzer import extract_aspects, extract_complaints
from backend.db import (
    compute_customer_insights,
    compute_dashboard_analytics,
    fetch_all_reviews,
    fetch_latest_reports,
    init_db,
    insert_review,
    insert_reviews_bulk,
    save_ai_report,
)
from backend.training.preprocess import preprocess_text

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB CSV upload limit
CORS(app, resources={r"/api/*": {"origins": "*"}})

DATABASE_PATH = PROJECT_ROOT / os.environ.get("DATABASE_PATH", "backend/database/feedback.db")
MODELS_DIR = PROJECT_ROOT / os.environ.get("MODELS_DIR", "backend/models")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")

MAX_REVIEW_LENGTH = 5000
MIN_REVIEW_LENGTH = 3
MAX_BULK_ROWS = 5000

init_db(DATABASE_PATH)


class ModelRegistry:
    """Loads Joblib ML artifacts without ever fabricating predictions or metrics."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self.model: Any = None
        self.vectorizer: Any = None
        self.metadata: Optional[Dict[str, Any]] = None
        self.load_error: Optional[str] = None
        self.reload()

    def reload(self) -> None:
        model_path = self.models_dir / "sentiment_model.joblib"
        vectorizer_path = self.models_dir / "tfidf_vectorizer.joblib"
        metadata_path = self.models_dir / "model_metadata.json"

        self.model = None
        self.vectorizer = None
        self.metadata = None
        self.load_error = None

        if not model_path.exists() or not vectorizer_path.exists():
            self.load_error = (
                "No trained ML model artifact found in backend/models/. "
                "Download the Amazon Fine Food Reviews dataset into backend/data/Reviews.csv "
                "and run: python backend/training/train_model.py"
            )
            return

        try:
            self.model = joblib.load(model_path)
            self.vectorizer = joblib.load(vectorizer_path)
            if metadata_path.exists():
                with metadata_path.open("r", encoding="utf-8") as fh:
                    self.metadata = json.load(fh)
        except Exception as exc:  # pragma: no cover
            self.model = None
            self.vectorizer = None
            self.metadata = None
            self.load_error = f"Failed to load saved model artifacts: {exc}"

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.vectorizer is not None

    @property
    def supports_confidence(self) -> bool:
        return bool(
            self.is_loaded
            and hasattr(self.model, "predict_proba")
            and callable(self.model.predict_proba)
        )

    @property
    def model_name(self) -> str:
        if self.metadata and self.metadata.get("best_model_name"):
            return str(self.metadata["best_model_name"])
        if self.model is not None:
            return type(self.model).__name__
        return "Unavailable"

    def predict(self, review_texts: List[str]) -> List[Tuple[str, str, Optional[float]]]:
        """
        Preprocess and predict sentiments for one or more reviews using the EXACT
        same preprocessing function used in train_model.py.
        """
        if not self.is_loaded:
            raise RuntimeError(self.load_error or "Trained model is unavailable.")

        cleaned_texts = [preprocess_text(text) for text in review_texts]
        features = self.vectorizer.transform(cleaned_texts)
        predictions = self.model.predict(features)

        confidences: List[Optional[float]] = [None] * len(review_texts)
        if self.supports_confidence:
            proba_matrix = self.model.predict_proba(features)
            confidences = [round(float(row.max()), 4) for row in proba_matrix]

        return [
            (cleaned, str(pred), conf)
            for cleaned, pred, conf in zip(cleaned_texts, predictions, confidences)
        ]


registry = ModelRegistry(MODELS_DIR)


def _detect_review_column(columns: List[str]) -> Optional[str]:
    """Identify the text column in an uploaded CSV (supports common headers)."""
    normalized = {col.strip().lower(): col for col in columns}
    for candidate in ("text", "review", "review_text", "feedback", "comment", "comments"):
        if candidate in normalized:
            return normalized[candidate]
    return None


@app.get("/api/health")
def health_check():
    """Return backend, database, ML model, and Gemini configuration health."""
    if not registry.is_loaded:
        registry.reload()

    return jsonify(
        {
            "status": "ok",
            "backend": "python-flask",
            "database_connected": DATABASE_PATH.exists(),
            "model_loaded": registry.is_loaded,
            "model_name": registry.model_name if registry.is_loaded else None,
            "supports_confidence": registry.supports_confidence,
            "model_metadata": registry.metadata if registry.is_loaded else None,
            "model_message": None if registry.is_loaded else registry.load_error,
            "gemini_configured": bool(os.environ.get("GEMINI_API_KEY")),
        }
    )


@app.post("/api/analyze")
def analyze_single_review():
    """Predict sentiment and extract aspects for a single customer review."""
    if not registry.is_loaded:
        registry.reload()
    if not registry.is_loaded:
        return (
            jsonify(
                {
                    "error": "Trained ML sentiment model is unavailable.",
                    "code": "MODEL_NOT_LOADED",
                    "instructions": registry.load_error,
                }
            ),
            503,
        )

    payload = request.get_json(silent=True) or {}
    review_text = payload.get("review_text") or payload.get("text") or ""

    if not isinstance(review_text, str):
        return jsonify({"error": "Review text must be a valid string."}), 400

    review_text = review_text.strip()
    if len(review_text) < MIN_REVIEW_LENGTH:
        return (
            jsonify(
                {
                    "error": f"Please enter at least {MIN_REVIEW_LENGTH} characters for analysis."
                }
            ),
            400,
        )
    if len(review_text) > MAX_REVIEW_LENGTH:
        return (
            jsonify(
                {
                    "error": f"Review exceeds maximum length of {MAX_REVIEW_LENGTH} characters."
                }
            ),
            400,
        )

    cleaned_text, sentiment, confidence = registry.predict([review_text])[0]
    aspects = extract_aspects(review_text)
    complaints = extract_complaints(review_text, sentiment, aspects)

    saved = insert_review(
        db_path=DATABASE_PATH,
        review_text=review_text,
        cleaned_text=cleaned_text,
        sentiment=sentiment,
        confidence=confidence,
        model_name=registry.model_name,
        aspects=aspects,
        complaints=complaints,
        source="single",
    )

    return jsonify(
        {
            "review": saved,
            "supports_confidence": registry.supports_confidence,
        }
    )


@app.post("/api/analyze-bulk")
def analyze_bulk_reviews():
    """Validate an uploaded CSV file, classify all reviews, and persist to SQLite."""
    if not registry.is_loaded:
        registry.reload()
    if not registry.is_loaded:
        return (
            jsonify(
                {
                    "error": "Trained ML sentiment model is unavailable.",
                    "code": "MODEL_NOT_LOADED",
                    "instructions": registry.load_error,
                }
            ),
            503,
        )

    if "file" not in request.files:
        return jsonify({"error": "Please upload a CSV file under the 'file' form field."}), 400

    uploaded = request.files["file"]
    filename = (uploaded.filename or "").strip()
    if not filename.lower().endswith(".csv"):
        return jsonify({"error": "Invalid file type. Only .csv files are supported."}), 400

    try:
        raw_bytes = uploaded.read()
        if not raw_bytes:
            return jsonify({"error": "Uploaded CSV file is empty."}), 400
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception:
        return (
            jsonify(
                {
                    "error": "Could not parse the uploaded CSV file. Ensure it is valid UTF-8 CSV."
                }
            ),
            400,
        )

    if df.empty:
        return jsonify({"error": "CSV file contains headers but no review rows."}), 400

    text_column = _detect_review_column(list(df.columns))
    if not text_column:
        return (
            jsonify(
                {
                    "error": (
                        "CSV must contain a review text column named one of: "
                        "Text, review, review_text, feedback, or comment."
                    )
                }
            ),
            400,
        )

    # Extract non-empty review texts up to the row safety cap
    raw_texts = [
        str(val).strip()
        for val in df[text_column].dropna().tolist()
        if len(str(val).strip()) >= MIN_REVIEW_LENGTH
    ]
    if not raw_texts:
        return jsonify({"error": "No valid non-empty review rows found in the CSV."}), 400

    if len(raw_texts) > MAX_BULK_ROWS:
        return (
            jsonify(
                {
                    "error": f"CSV exceeds the {MAX_BULK_ROWS:,}-row safety limit per upload."
                }
            ),
            400,
        )

    # Optional timestamp column support if provided in CSV
    date_col = None
    for col in df.columns:
        if col.strip().lower() in ("date", "created_at", "timestamp"):
            date_col = col
            break

    predictions = registry.predict(raw_texts)
    records: List[Dict[str, Any]] = []
    for idx, (review_text, (cleaned_text, sentiment, confidence)) in enumerate(
        zip(raw_texts, predictions)
    ):
        trimmed_text = review_text[:MAX_REVIEW_LENGTH]
        aspects = extract_aspects(trimmed_text)
        complaints = extract_complaints(trimmed_text, sentiment, aspects)
        rec: Dict[str, Any] = {
            "review_text": trimmed_text,
            "cleaned_text": cleaned_text,
            "sentiment": sentiment,
            "confidence": confidence,
            "model_name": registry.model_name,
            "aspects": aspects,
            "complaints": complaints,
            "source": "bulk",
        }
        if date_col and idx < len(df):
            raw_date = df[date_col].iloc[idx]
            if pd.notna(raw_date):
                parsed = pd.to_datetime(raw_date, errors="coerce", utc=True)
                if pd.notna(parsed):
                    rec["created_at"] = parsed.isoformat()
        records.append(rec)

    stored = insert_reviews_bulk(DATABASE_PATH, records)

    summary = {
        "total": len(stored),
        "positive": sum(1 for r in stored if r["sentiment"] == "Positive"),
        "neutral": sum(1 for r in stored if r["sentiment"] == "Neutral"),
        "negative": sum(1 for r in stored if r["sentiment"] == "Negative"),
    }

    return jsonify(
        {
            "filename": filename,
            "text_column": text_column,
            "summary": summary,
            "supports_confidence": registry.supports_confidence,
            "results": stored,
        }
    )


@app.get("/api/dashboard")
def get_dashboard():
    """Return real aggregate KPIs, pie chart, monthly trends, and top complaints from SQLite."""
    return jsonify(compute_dashboard_analytics(DATABASE_PATH))


@app.get("/api/insights")
def get_insights():
    """Return aspect-wise sentiment, positive/negative samples, and improvement opportunities."""
    return jsonify(compute_customer_insights(DATABASE_PATH))


@app.get("/api/reviews")
def get_reviews():
    """Return stored analyzed reviews with optional sentiment filter."""
    sentiment = request.args.get("sentiment")
    try:
        limit = min(max(int(request.args.get("limit", 100)), 1), 500)
    except ValueError:
        limit = 100
    reviews = fetch_all_reviews(DATABASE_PATH, sentiment=sentiment, limit=limit)
    return jsonify({"reviews": reviews})


@app.get("/api/reports")
def get_reports():
    """Return previously generated Gemini executive reports from SQLite."""
    return jsonify({"reports": fetch_latest_reports(DATABASE_PATH, limit=10)})


@app.get("/api/sample-csv")
def download_sample_csv():
    """Provide a clean CSV template illustrating the expected column format for bulk uploads."""
    csv_body = (
        "Text,Date\n"
        '"The roasted coffee beans arrived fresh and rich in flavor, great value for the price.",2026-09-12\n'
        '"Package arrived three days late and the outer box was crushed with a torn seal.",2026-10-04\n'
        '"Decent snack overall. Taste is fine but slightly expensive for the portion size.",2026-10-19\n'
        '"Customer service replaced my damaged jar quickly and politely.",2026-11-02\n'
    )
    return Response(
        csv_body,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_customer_reviews.csv"},
    )


@app.post("/api/generate-report")
def generate_ai_report():
    """
    Generate an executive customer feedback report using the Google Gemini API
    grounded strictly in real SQLite aggregate metrics and analyzed review samples.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return (
            jsonify(
                {
                    "error": (
                        "GEMINI_API_KEY is not configured on the backend server. "
                        "Set GEMINI_API_KEY in your server environment variables."
                    )
                }
            ),
            503,
        )

    analytics = compute_dashboard_analytics(DATABASE_PATH)
    totals = analytics["totals"]
    if totals["total_reviews"] == 0:
        return (
            jsonify(
                {
                    "error": (
                        "No analyzed customer reviews exist in the database yet. "
                        "Analyze single or bulk reviews before generating an AI report."
                    )
                }
            ),
            400,
        )

    insights = compute_customer_insights(DATABASE_PATH)
    sample_positive = [r["review_text"][:260] for r in insights["common_positive_feedback"][:8]]
    sample_negative = [r["review_text"][:260] for r in insights["common_negative_feedback"][:10]]

    prompt = f"""
You are a senior customer experience strategist. Analyze ONLY the verified customer feedback statistics and review excerpts provided below. Do NOT invent metrics, percentages, or complaints not supported by the data.

Verified Aggregate Statistics (from ML Sentiment Model & SQLite):
- Total Reviews Analyzed: {totals['total_reviews']}
- Positive Reviews: {totals['positive_reviews']}
- Neutral Reviews: {totals['neutral_reviews']}
- Negative Reviews: {totals['negative_reviews']}
- Satisfaction Rate: {totals['satisfaction_rate']}%

Top Reported Complaints:
{json.dumps(analytics['top_complaints'], indent=2)}

Aspect-Wise Sentiment Breakdown:
{json.dumps(analytics['aspect_breakdown'], indent=2)}

Representative Negative Review Excerpts:
{json.dumps(sample_negative, indent=2)}

Representative Positive Review Excerpts:
{json.dumps(sample_positive, indent=2)}

Return ONLY valid JSON matching this exact schema:
{{
  "summary": "A concise 3-4 sentence executive summary referencing the real counts and themes.",
  "major_complaints": ["3 to 5 specific complaint findings grounded in the data"],
  "satisfaction_insights": ["3 to 5 objective observations about what drives customer satisfaction or neutrality"],
  "recommendations": ["4 to 6 concrete, prioritized business improvement actions tied directly to the findings"]
}}
""".strip()

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )
        raw_text = (response.text or "").strip()
        parsed = json.loads(raw_text)
    except Exception as exc:
        return (
            jsonify(
                {
                    "error": f"Failed to generate report from Google Gemini API: {exc}",
                }
            ),
            502,
        )

    saved_report = save_ai_report(
        db_path=DATABASE_PATH,
        summary=str(parsed.get("summary", "")).strip(),
        major_complaints=[str(x) for x in parsed.get("major_complaints", [])],
        satisfaction_insights=[str(x) for x in parsed.get("satisfaction_insights", [])],
        recommendations=[str(x) for x in parsed.get("recommendations", [])],
        review_count_snapshot=totals["total_reviews"],
        model_used=GEMINI_MODEL,
    )

    return jsonify(
        {
            "report": saved_report,
            "grounded_totals": totals,
        }
    )


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    print(f"Starting Flask REST API on http://{host}:{port}")
    app.run(host=host, port=port, debug=debug)
