"""
SQLite Persistence & Analytics Query Layer
==========================================
Stores analyzed reviews, sentiment predictions, detected aspects, complaints,
timestamps, and generated AI executive reports in SQLite using parameterized SQL.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with Row access and foreign-key safety."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    """Create application tables and indexes if they do not yet exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                review_text TEXT NOT NULL,
                cleaned_text TEXT NOT NULL,
                sentiment TEXT NOT NULL CHECK (sentiment IN ('Positive', 'Negative', 'Neutral')),
                confidence REAL,
                model_name TEXT NOT NULL,
                aspects TEXT NOT NULL DEFAULT '[]',
                complaints TEXT NOT NULL DEFAULT '[]',
                source TEXT NOT NULL DEFAULT 'single',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_reviews_sentiment ON reviews(sentiment)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_reviews_created_at ON reviews(created_at)
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ai_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                summary TEXT NOT NULL,
                major_complaints TEXT NOT NULL DEFAULT '[]',
                satisfaction_insights TEXT NOT NULL DEFAULT '[]',
                recommendations TEXT NOT NULL DEFAULT '[]',
                review_count_snapshot INTEGER NOT NULL,
                model_used TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def insert_review(
    db_path: Path,
    review_text: str,
    cleaned_text: str,
    sentiment: str,
    confidence: Optional[float],
    model_name: str,
    aspects: List[str],
    complaints: List[str],
    source: str = "single",
    created_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Insert one analyzed review record using parameterized SQL."""
    timestamp = created_at or datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO reviews (
                review_text, cleaned_text, sentiment, confidence,
                model_name, aspects, complaints, source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                review_text,
                cleaned_text,
                sentiment,
                confidence,
                model_name,
                json.dumps(aspects),
                json.dumps(complaints),
                source,
                timestamp,
            ),
        )
        conn.commit()
        review_id = cursor.lastrowid

    return {
        "id": review_id,
        "review_text": review_text,
        "cleaned_text": cleaned_text,
        "sentiment": sentiment,
        "confidence": confidence,
        "model_name": model_name,
        "aspects": aspects,
        "complaints": complaints,
        "source": source,
        "created_at": timestamp,
    }


def insert_reviews_bulk(db_path: Path, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Insert multiple analyzed reviews in a single transaction."""
    if not records:
        return []

    stored: List[Dict[str, Any]] = []
    with get_connection(db_path) as conn:
        for rec in records:
            timestamp = rec.get("created_at") or datetime.now(timezone.utc).isoformat()
            cursor = conn.execute(
                """
                INSERT INTO reviews (
                    review_text, cleaned_text, sentiment, confidence,
                    model_name, aspects, complaints, source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["review_text"],
                    rec["cleaned_text"],
                    rec["sentiment"],
                    rec.get("confidence"),
                    rec["model_name"],
                    json.dumps(rec.get("aspects", [])),
                    json.dumps(rec.get("complaints", [])),
                    rec.get("source", "bulk"),
                    timestamp,
                ),
            )
            stored.append({**rec, "id": cursor.lastrowid, "created_at": timestamp})
        conn.commit()
    return stored


def _deserialize_row(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "review_text": row["review_text"],
        "cleaned_text": row["cleaned_text"],
        "sentiment": row["sentiment"],
        "confidence": row["confidence"],
        "model_name": row["model_name"],
        "aspects": json.loads(row["aspects"] or "[]"),
        "complaints": json.loads(row["complaints"] or "[]"),
        "source": row["source"],
        "created_at": row["created_at"],
    }


def fetch_all_reviews(
    db_path: Path,
    sentiment: Optional[str] = None,
    limit: int = 200,
) -> List[Dict[str, Any]]:
    """Retrieve stored reviews ordered newest-first with optional sentiment filter."""
    with get_connection(db_path) as conn:
        if sentiment in ("Positive", "Negative", "Neutral"):
            rows = conn.execute(
                """
                SELECT * FROM reviews
                WHERE sentiment = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (sentiment, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM reviews
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

    return [_deserialize_row(r) for r in rows]


def compute_dashboard_analytics(db_path: Path) -> Dict[str, Any]:
    """Compute real aggregate statistics directly from SQLite rows."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM reviews ORDER BY created_at ASC, id ASC"
        ).fetchall()

    total = len(rows)
    counts = Counter()
    monthly_map: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"Positive": 0, "Negative": 0, "Neutral": 0, "total": 0}
    )
    complaint_counts: Counter[str] = Counter()
    aspect_sentiment: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"Positive": 0, "Negative": 0, "Neutral": 0, "total": 0}
    )

    deserialized = [_deserialize_row(r) for r in rows]

    for item in deserialized:
        sentiment = item["sentiment"]
        counts[sentiment] += 1

        month_key = (item["created_at"] or "")[:7] or "Unknown"
        monthly_map[month_key][sentiment] += 1
        monthly_map[month_key]["total"] += 1

        for comp in item["complaints"]:
            complaint_counts[comp] += 1

        for aspect in item["aspects"]:
            aspect_sentiment[aspect][sentiment] += 1
            aspect_sentiment[aspect]["total"] += 1

    positive = counts["Positive"]
    negative = counts["Negative"]
    neutral = counts["Neutral"]

    satisfaction_rate = round((positive / total) * 100, 1) if total > 0 else None

    monthly_trends = [
        {"month": month, **vals} for month, vals in sorted(monthly_map.items())
    ]

    top_complaints = [
        {
            "complaint": name,
            "count": count,
            "share": round((count / max(negative, 1)) * 100, 1),
        }
        for name, count in complaint_counts.most_common(8)
    ]

    aspect_breakdown = [
        {
            "aspect": aspect,
            "Positive": vals["Positive"],
            "Neutral": vals["Neutral"],
            "Negative": vals["Negative"],
            "total": vals["total"],
            "positive_rate": round((vals["Positive"] / vals["total"]) * 100, 1)
            if vals["total"] > 0
            else 0.0,
        }
        for aspect, vals in sorted(
            aspect_sentiment.items(), key=lambda kv: kv[1]["total"], reverse=True
        )
    ]

    recent_reviews = list(reversed(deserialized[-15:]))

    return {
        "totals": {
            "total_reviews": total,
            "positive_reviews": positive,
            "negative_reviews": negative,
            "neutral_reviews": neutral,
            "satisfaction_rate": satisfaction_rate,
        },
        "sentiment_distribution": [
            {"name": "Positive", "value": positive},
            {"name": "Neutral", "value": neutral},
            {"name": "Negative", "value": negative},
        ],
        "monthly_trends": monthly_trends,
        "top_complaints": top_complaints,
        "aspect_breakdown": aspect_breakdown,
        "recent_reviews": recent_reviews,
    }


def compute_customer_insights(db_path: Path) -> Dict[str, Any]:
    """Compute common positive/negative themes, top complaints, and aspect opportunities."""
    analytics = compute_dashboard_analytics(db_path)
    reviews = fetch_all_reviews(db_path, limit=500)

    positive_samples = [r for r in reviews if r["sentiment"] == "Positive"][:12]
    negative_samples = [r for r in reviews if r["sentiment"] == "Negative"][:12]

    # Identify improvement opportunities strictly from aspects with negative mentions
    opportunities = []
    for item in analytics["aspect_breakdown"]:
        if item["Negative"] > 0:
            neg_rate = round((item["Negative"] / item["total"]) * 100, 1)
            opportunities.append(
                {
                    "aspect": item["aspect"],
                    "negative_count": item["Negative"],
                    "total_mentions": item["total"],
                    "negative_rate": neg_rate,
                    "priority": "High" if neg_rate >= 40 else ("Medium" if neg_rate >= 20 else "Low"),
                }
            )
    opportunities.sort(key=lambda x: (x["negative_count"], x["negative_rate"]), reverse=True)

    # Most praised aspects (aspects with positive mentions)
    strengths = [
        {
            "aspect": item["aspect"],
            "positive_count": item["Positive"],
            "total_mentions": item["total"],
            "positive_rate": item["positive_rate"],
        }
        for item in analytics["aspect_breakdown"]
        if item["Positive"] > 0
    ]
    strengths.sort(key=lambda x: (x["positive_count"], x["positive_rate"]), reverse=True)

    return {
        "totals": analytics["totals"],
        "aspect_breakdown": analytics["aspect_breakdown"],
        "top_complaints": analytics["top_complaints"],
        "common_positive_feedback": positive_samples,
        "common_negative_feedback": negative_samples,
        "strengths": strengths,
        "improvement_opportunities": opportunities,
    }


def save_ai_report(
    db_path: Path,
    summary: str,
    major_complaints: List[str],
    satisfaction_insights: List[str],
    recommendations: List[str],
    review_count_snapshot: int,
    model_used: str,
) -> Dict[str, Any]:
    """Persist a generated Gemini report in SQLite."""
    timestamp = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO ai_reports (
                summary, major_complaints, satisfaction_insights,
                recommendations, review_count_snapshot, model_used, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                summary,
                json.dumps(major_complaints),
                json.dumps(satisfaction_insights),
                json.dumps(recommendations),
                review_count_snapshot,
                model_used,
                timestamp,
            ),
        )
        conn.commit()
        report_id = cursor.lastrowid

    return {
        "id": report_id,
        "summary": summary,
        "major_complaints": major_complaints,
        "satisfaction_insights": satisfaction_insights,
        "recommendations": recommendations,
        "review_count_snapshot": review_count_snapshot,
        "model_used": model_used,
        "created_at": timestamp,
    }


def fetch_latest_reports(db_path: Path, limit: int = 5) -> List[Dict[str, Any]]:
    """Retrieve previously generated AI executive reports."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM ai_reports ORDER BY created_at DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()

    return [
        {
            "id": r["id"],
            "summary": r["summary"],
            "major_complaints": json.loads(r["major_complaints"] or "[]"),
            "satisfaction_insights": json.loads(r["satisfaction_insights"] or "[]"),
            "recommendations": json.loads(r["recommendations"] or "[]"),
            "review_count_snapshot": r["review_count_snapshot"],
            "model_used": r["model_used"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]
