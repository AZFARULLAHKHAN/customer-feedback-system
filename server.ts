import "dotenv/config";
import express, { type Request, type Response } from "express";
import fs from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import multer from "multer";
import Papa from "papaparse";
import { GoogleGenAI, Type } from "@google/genai";
import {
  extractAspects,
  extractComplaints,
  PortableModelRunner,
} from "./server/mlEngine.ts";

const PORT = 3000;
const PROJECT_ROOT = process.cwd();
const DATABASE_PATH = path.resolve(
  PROJECT_ROOT,
  process.env.DATABASE_PATH || "backend/database/feedback.db"
);
const MODELS_DIR = path.resolve(
  PROJECT_ROOT,
  process.env.MODELS_DIR || "backend/models"
);
const FLASK_BACKEND_URL = (process.env.FLASK_BACKEND_URL || "").trim().replace(/\/+$/, "");
const GEMINI_MODEL = (process.env.GEMINI_MODEL || "gemini-4-hydrogen").trim();

const MIN_REVIEW_LENGTH = 3;
const MAX_REVIEW_LENGTH = 5000;
const MAX_BULK_ROWS = 5000;

interface StoredReviewRow {
  id: number;
  review_text: string;
  cleaned_text: string;
  sentiment: "Positive" | "Negative" | "Neutral";
  confidence: number | null;
  model_name: string;
  aspects: string;
  complaints: string;
  source: string;
  created_at: string;
}

interface DeserializedReview {
  id: number;
  review_text: string;
  cleaned_text: string;
  sentiment: "Positive" | "Negative" | "Neutral";
  confidence: number | null;
  model_name: string;
  aspects: string[];
  complaints: string[];
  source: string;
  created_at: string;
}

interface StoredReportRow {
  id: number;
  summary: string;
  major_complaints: string;
  satisfaction_insights: string;
  recommendations: string;
  review_count_snapshot: number;
  model_used: string;
  created_at: string;
}

function initDatabase(): DatabaseSync {
  fs.mkdirSync(path.dirname(DATABASE_PATH), { recursive: true });
  const db = new DatabaseSync(DATABASE_PATH);
  db.exec(`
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
    );
    CREATE INDEX IF NOT EXISTS idx_reviews_sentiment ON reviews(sentiment);
    CREATE INDEX IF NOT EXISTS idx_reviews_created_at ON reviews(created_at);
    CREATE TABLE IF NOT EXISTS ai_reports (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      summary TEXT NOT NULL,
      major_complaints TEXT NOT NULL DEFAULT '[]',
      satisfaction_insights TEXT NOT NULL DEFAULT '[]',
      recommendations TEXT NOT NULL DEFAULT '[]',
      review_count_snapshot INTEGER NOT NULL,
      model_used TEXT NOT NULL,
      created_at TEXT NOT NULL
    );
  `);
  return db;
}

const db = initDatabase();
const modelRunner = new PortableModelRunner(MODELS_DIR);

function safeJsonParse<T>(raw: string | null | undefined, fallback: T): T {
  if (!raw) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function deserializeReview(row: StoredReviewRow): DeserializedReview {
  return {
    id: row.id,
    review_text: row.review_text,
    cleaned_text: row.cleaned_text,
    sentiment: row.sentiment,
    confidence: row.confidence,
    model_name: row.model_name,
    aspects: safeJsonParse<string[]>(row.aspects, []),
    complaints: safeJsonParse<string[]>(row.complaints, []),
    source: row.source,
    created_at: row.created_at,
  };
}

function inspectTrainedModelStatus() {
  if (!modelRunner.isLoaded) {
    modelRunner.reload();
  }

  return {
    modelLoaded: modelRunner.isLoaded,
    modelName: modelRunner.modelName,
    supportsConfidence: modelRunner.supportsConfidence,
    metadata: modelRunner.modelMetadata,
    modelMessage: modelRunner.isLoaded ? null : modelRunner.errorMessage,
  };
}

function computeDashboardAnalytics() {
  const rows = db
    .prepare("SELECT * FROM reviews ORDER BY created_at ASC, id ASC")
    .all() as unknown as StoredReviewRow[];

  const reviews = rows.map(deserializeReview);
  const total = reviews.length;

  let positive = 0;
  let negative = 0;
  let neutral = 0;

  const monthlyMap = new Map<
    string,
    { month: string; Positive: number; Negative: number; Neutral: number; total: number }
  >();
  const complaintCounts = new Map<string, number>();
  const aspectMap = new Map<
    string,
    { aspect: string; Positive: number; Neutral: number; Negative: number; total: number }
  >();

  for (const item of reviews) {
    if (item.sentiment === "Positive") positive += 1;
    else if (item.sentiment === "Negative") negative += 1;
    else neutral += 1;

    const monthKey = (item.created_at || "").slice(0, 7) || "Unknown";
    if (!monthlyMap.has(monthKey)) {
      monthlyMap.set(monthKey, {
        month: monthKey,
        Positive: 0,
        Negative: 0,
        Neutral: 0,
        total: 0,
      });
    }
    const mEntry = monthlyMap.get(monthKey)!;
    mEntry[item.sentiment] += 1;
    mEntry.total += 1;

    for (const comp of item.complaints) {
      complaintCounts.set(comp, (complaintCounts.get(comp) || 0) + 1);
    }

    for (const aspect of item.aspects) {
      if (!aspectMap.has(aspect)) {
        aspectMap.set(aspect, {
          aspect,
          Positive: 0,
          Neutral: 0,
          Negative: 0,
          total: 0,
        });
      }
      const aEntry = aspectMap.get(aspect)!;
      aEntry[item.sentiment] += 1;
      aEntry.total += 1;
    }
  }

  const satisfactionRate = total > 0 ? Math.round((positive / total) * 1000) / 10 : null;

  const monthlyTrends = Array.from(monthlyMap.values()).sort((a, b) =>
    a.month.localeCompare(b.month)
  );

  const topComplaints = Array.from(complaintCounts.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 8)
    .map(([complaint, count]) => ({
      complaint,
      count,
      share: Math.round((count / Math.max(negative, 1)) * 1000) / 10,
    }));

  const aspectBreakdown = Array.from(aspectMap.values())
    .sort((a, b) => b.total - a.total)
    .map((entry) => ({
      ...entry,
      positive_rate: entry.total > 0 ? Math.round((entry.Positive / entry.total) * 1000) / 10 : 0,
    }));

  const recentReviews = reviews.slice(-15).reverse();

  return {
    totals: {
      total_reviews: total,
      positive_reviews: positive,
      negative_reviews: negative,
      neutral_reviews: neutral,
      satisfaction_rate: satisfactionRate,
    },
    sentiment_distribution: [
      { name: "Positive", value: positive },
      { name: "Neutral", value: neutral },
      { name: "Negative", value: negative },
    ],
    monthly_trends: monthlyTrends,
    top_complaints: topComplaints,
    aspect_breakdown: aspectBreakdown,
    recent_reviews: recentReviews,
  };
}

function computeCustomerInsights() {
  const analytics = computeDashboardAnalytics();
  const rows = db
    .prepare("SELECT * FROM reviews ORDER BY created_at DESC, id DESC LIMIT 500")
    .all() as unknown as StoredReviewRow[];
  const reviews = rows.map(deserializeReview);

  const positiveSamples = reviews.filter((r) => r.sentiment === "Positive").slice(0, 12);
  const negativeSamples = reviews.filter((r) => r.sentiment === "Negative").slice(0, 12);

  const opportunities = analytics.aspect_breakdown
    .filter((item) => item.Negative > 0)
    .map((item) => {
      const negativeRate = Math.round((item.Negative / item.total) * 1000) / 10;
      const priority =
        negativeRate >= 40 ? "High" : negativeRate >= 20 ? "Medium" : "Low";
      return {
        aspect: item.aspect,
        negative_count: item.Negative,
        total_mentions: item.total,
        negative_rate: negativeRate,
        priority,
      };
    })
    .sort((a, b) => b.negative_count - a.negative_count || b.negative_rate - a.negative_rate);

  const strengths = analytics.aspect_breakdown
    .filter((item) => item.Positive > 0)
    .map((item) => ({
      aspect: item.aspect,
      positive_count: item.Positive,
      total_mentions: item.total,
      positive_rate: item.positive_rate,
    }))
    .sort((a, b) => b.positive_count - a.positive_count || b.positive_rate - a.positive_rate);

  return {
    totals: analytics.totals,
    aspect_breakdown: analytics.aspect_breakdown,
    top_complaints: analytics.top_complaints,
    common_positive_feedback: positiveSamples,
    common_negative_feedback: negativeSamples,
    strengths,
    improvement_opportunities: opportunities,
  };
}

function fetchLatestReports(limit = 10) {
  const rows = db
    .prepare("SELECT * FROM ai_reports ORDER BY created_at DESC, id DESC LIMIT ?")
    .all(limit) as unknown as StoredReportRow[];

  return rows.map((row) => ({
    id: row.id,
    summary: row.summary,
    major_complaints: safeJsonParse<string[]>(row.major_complaints, []),
    satisfaction_insights: safeJsonParse<string[]>(row.satisfaction_insights, []),
    recommendations: safeJsonParse<string[]>(row.recommendations, []),
    review_count_snapshot: row.review_count_snapshot,
    model_used: row.model_used,
    created_at: row.created_at,
  }));
}

async function proxyToFlask(req: Request, res: Response): Promise<boolean> {
  if (!FLASK_BACKEND_URL) return false;
  try {
    const targetUrl = `${FLASK_BACKEND_URL}${req.originalUrl}`;
    const headers: Record<string, string> = {};
    if (req.headers["content-type"]) {
      headers["content-type"] = String(req.headers["content-type"]);
    }

    const init: RequestInit = {
      method: req.method,
      headers,
    };

    if (req.method !== "GET" && req.method !== "HEAD") {
      if (req.is("multipart/form-data")) {
        const chunks: Buffer[] = [];
        for await (const chunk of req) {
          chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
        }
        init.body = Buffer.concat(chunks);
      } else {
        init.body = JSON.stringify(req.body ?? {});
      }
    }

    const upstream = await fetch(targetUrl, init);
    const contentType = upstream.headers.get("content-type") || "application/json";
    res.status(upstream.status).setHeader("content-type", contentType);
    const disposition = upstream.headers.get("content-disposition");
    if (disposition) {
      res.setHeader("content-disposition", disposition);
    }
    const buffer = Buffer.from(await upstream.arrayBuffer());
    res.send(buffer);
    return true;
  } catch (err) {
    res.status(502).json({
      error: `Unable to reach Python Flask backend at ${FLASK_BACKEND_URL}. Verify 'python backend/app.py' is running.`,
      details: err instanceof Error ? err.message : String(err),
    });
    return true;
  }
}

async function startServer() {
  const app = express();

  // If FLASK_BACKEND_URL is configured, forward all /api/* requests directly to Python Flask
  if (FLASK_BACKEND_URL) {
    app.use("/api", async (req, res, next) => {
      if (req.is("multipart/form-data")) {
        await proxyToFlask(req, res);
        return;
      }
      next();
    });
  }

  app.use(express.json({ limit: "2mb" }));

  if (FLASK_BACKEND_URL) {
    app.use("/api", async (req, res) => {
      await proxyToFlask(req, res);
    });
  }

  const upload = multer({
    storage: multer.memoryStorage(),
    limits: { fileSize: 5 * 1024 * 1024 },
  });

  // 1. GET /api/health
  app.get("/api/health", (_req, res) => {
    const modelState = inspectTrainedModelStatus();
    res.json({
      status: "ok",
      backend: "express-sqlite-bridge",
      database_connected: fs.existsSync(DATABASE_PATH),
      model_loaded: modelState.modelLoaded,
      model_name: modelState.modelName,
      supports_confidence: modelState.supportsConfidence,
      model_metadata: modelState.metadata,
      model_message: modelState.modelMessage,
      gemini_configured: Boolean(process.env.GEMINI_API_KEY),
    });
  });

  // 2. POST /api/analyze
  app.post("/api/analyze", (req, res) => {
    const reviewText =
      typeof req.body?.review_text === "string"
        ? req.body.review_text.trim()
        : typeof req.body?.text === "string"
          ? req.body.text.trim()
          : "";

    if (reviewText.length < MIN_REVIEW_LENGTH) {
      res.status(400).json({
        error: `Please enter at least ${MIN_REVIEW_LENGTH} characters for analysis.`,
      });
      return;
    }
    if (reviewText.length > MAX_REVIEW_LENGTH) {
      res.status(400).json({
        error: `Review exceeds maximum length of ${MAX_REVIEW_LENGTH} characters.`,
      });
      return;
    }

    const modelState = inspectTrainedModelStatus();
    if (!modelState.modelLoaded) {
      res.status(503).json({
        error: "Trained ML sentiment model is unavailable.",
        code: "MODEL_NOT_LOADED",
        instructions: modelState.modelMessage,
      });
      return;
    }

    const prediction = modelRunner.predict(reviewText);
    const aspects = extractAspects(reviewText);
    const complaints = extractComplaints(reviewText, prediction.sentiment, aspects);
    const timestamp = new Date().toISOString();

    const insertStmt = db.prepare(`
      INSERT INTO reviews (
        review_text, cleaned_text, sentiment, confidence,
        model_name, aspects, complaints, source, created_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);
    const insertResult = insertStmt.run(
      reviewText,
      prediction.cleanedText,
      prediction.sentiment,
      prediction.confidence,
      prediction.modelName,
      JSON.stringify(aspects),
      JSON.stringify(complaints),
      "single",
      timestamp
    );

    res.json({
      review: {
        id: Number(insertResult.lastInsertRowid),
        review_text: reviewText,
        cleaned_text: prediction.cleanedText,
        sentiment: prediction.sentiment,
        confidence: prediction.confidence,
        model_name: prediction.modelName,
        aspects,
        complaints,
        source: "single",
        created_at: timestamp,
      },
      supports_confidence: modelState.supportsConfidence,
    });
  });

  // 3. POST /api/analyze-bulk
  app.post("/api/analyze-bulk", upload.single("file"), (req, res) => {
    if (!req.file) {
      res.status(400).json({ error: "Please upload a CSV file under the 'file' form field." });
      return;
    }

    const filename = (req.file.originalname || "").trim();
    if (!filename.toLowerCase().endsWith(".csv")) {
      res.status(400).json({ error: "Invalid file type. Only .csv files are supported." });
      return;
    }

    const csvText = req.file.buffer.toString("utf-8").trim();
    if (!csvText) {
      res.status(400).json({ error: "Uploaded CSV file is empty." });
      return;
    }

    const parsed = Papa.parse<Record<string, string>>(csvText, {
      header: true,
      skipEmptyLines: true,
    });

    if (parsed.errors.length > 0 && parsed.data.length === 0) {
      res.status(400).json({
        error: "Could not parse the uploaded CSV file. Ensure it is valid UTF-8 CSV.",
      });
      return;
    }

    const fields = parsed.meta.fields || [];
    const reviewCol = fields.find((col) =>
      ["text", "review", "review_text", "feedback", "comment", "comments"].includes(
        col.trim().toLowerCase()
      )
    );

    if (!reviewCol) {
      res.status(400).json({
        error:
          "CSV must contain a review text column named one of: Text, review, review_text, feedback, or comment.",
      });
      return;
    }

    const dateCol = fields.find((col) =>
      ["date", "created_at", "timestamp"].includes(col.trim().toLowerCase())
    );

    const validRows = parsed.data.filter(
      (row) => String(row[reviewCol] || "").trim().length >= MIN_REVIEW_LENGTH
    );

    if (validRows.length === 0) {
      res.status(400).json({ error: "No valid non-empty review rows found in the CSV." });
      return;
    }

    if (validRows.length > MAX_BULK_ROWS) {
      res.status(400).json({
        error: `CSV exceeds the ${MAX_BULK_ROWS.toLocaleString()}-row safety limit per upload.`,
      });
      return;
    }

    const modelState = inspectTrainedModelStatus();
    if (!modelState.modelLoaded) {
      res.status(503).json({
        error: `CSV validation passed (${validRows.length} valid reviews in column '${reviewCol}'), but no trained ML sentiment model is loaded.`,
        code: "MODEL_NOT_LOADED",
        validated_rows: validRows.length,
        text_column: reviewCol,
        instructions: modelState.modelMessage,
      });
      return;
    }

    const insertStmt = db.prepare(`
      INSERT INTO reviews (
        review_text, cleaned_text, sentiment, confidence,
        model_name, aspects, complaints, source, created_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);

    const stored: DeserializedReview[] = [];
    let positive = 0;
    let neutral = 0;
    let negative = 0;

    db.exec("BEGIN");
    try {
      for (const row of validRows) {
        const reviewText = String(row[reviewCol] || "").trim().slice(0, MAX_REVIEW_LENGTH);
        const prediction = modelRunner.predict(reviewText);
        const aspects = extractAspects(reviewText);
        const complaints = extractComplaints(reviewText, prediction.sentiment, aspects);

        let createdAt = new Date().toISOString();
        if (dateCol && row[dateCol]) {
          const parsedDate = new Date(String(row[dateCol]).trim());
          if (!Number.isNaN(parsedDate.getTime())) {
            createdAt = parsedDate.toISOString();
          }
        }

        const result = insertStmt.run(
          reviewText,
          prediction.cleanedText,
          prediction.sentiment,
          prediction.confidence,
          prediction.modelName,
          JSON.stringify(aspects),
          JSON.stringify(complaints),
          "bulk",
          createdAt
        );

        if (prediction.sentiment === "Positive") positive += 1;
        else if (prediction.sentiment === "Negative") negative += 1;
        else neutral += 1;

        stored.push({
          id: Number(result.lastInsertRowid),
          review_text: reviewText,
          cleaned_text: prediction.cleanedText,
          sentiment: prediction.sentiment,
          confidence: prediction.confidence,
          model_name: prediction.modelName,
          aspects,
          complaints,
          source: "bulk",
          created_at: createdAt,
        });
      }
      db.exec("COMMIT");
    } catch (err) {
      db.exec("ROLLBACK");
      res.status(500).json({
        error: `Failed to store bulk analysis results: ${
          err instanceof Error ? err.message : String(err)
        }`,
      });
      return;
    }

    res.json({
      filename,
      text_column: reviewCol,
      summary: {
        total: stored.length,
        positive,
        neutral,
        negative,
      },
      supports_confidence: modelState.supportsConfidence,
      results: stored,
    });
  });

  // 4. GET /api/dashboard
  app.get("/api/dashboard", (_req, res) => {
    res.json(computeDashboardAnalytics());
  });

  // 5. GET /api/insights
  app.get("/api/insights", (_req, res) => {
    res.json(computeCustomerInsights());
  });

  // 6. GET /api/reviews
  app.get("/api/reviews", (req, res) => {
    const sentiment = typeof req.query.sentiment === "string" ? req.query.sentiment : "";
    const parsedLimit = Number.parseInt(String(req.query.limit || "100"), 10);
    const limit = Number.isFinite(parsedLimit) ? Math.min(Math.max(parsedLimit, 1), 500) : 100;

    let rows: StoredReviewRow[];
    if (sentiment === "Positive" || sentiment === "Negative" || sentiment === "Neutral") {
      rows = db
        .prepare(
          "SELECT * FROM reviews WHERE sentiment = ? ORDER BY created_at DESC, id DESC LIMIT ?"
        )
        .all(sentiment, limit) as unknown as StoredReviewRow[];
    } else {
      rows = db
        .prepare("SELECT * FROM reviews ORDER BY created_at DESC, id DESC LIMIT ?")
        .all(limit) as unknown as StoredReviewRow[];
    }

    res.json({ reviews: rows.map(deserializeReview) });
  });

  // 7. GET /api/reports
  app.get("/api/reports", (_req, res) => {
    res.json({ reports: fetchLatestReports(10) });
  });

  // 8. GET /api/sample-csv
  app.get("/api/sample-csv", (_req, res) => {
    const csvBody = [
      "Text,Date",
      '"The roasted coffee beans arrived fresh and rich in flavor, great value for the price.",2026-09-12',
      '"Package arrived three days late and the outer box was crushed with a torn seal.",2026-10-04',
      '"Decent snack overall. Taste is fine but slightly expensive for the portion size.",2026-10-19',
      '"Customer service replaced my damaged jar quickly and politely.",2026-11-02',
    ].join("\n");
    res.setHeader("Content-Type", "text/csv; charset=utf-8");
    res.setHeader("Content-Disposition", "attachment; filename=sample_customer_reviews.csv");
    res.send(csvBody);
  });

  // 9. POST /api/generate-report
  app.post("/api/generate-report", async (_req, res) => {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      res.status(503).json({
        error:
          "GEMINI_API_KEY is not configured on the backend server. Configure it in server environment secrets.",
      });
      return;
    }

    const analytics = computeDashboardAnalytics();
    const { totals } = analytics;
    if (totals.total_reviews === 0) {
      res.status(400).json({
        error:
          "No analyzed customer reviews exist in the database yet. Analyze single or bulk reviews before generating an AI report.",
      });
      return;
    }

    const insights = computeCustomerInsights();
    const samplePositive = insights.common_positive_feedback
      .slice(0, 8)
      .map((r) => r.review_text.slice(0, 260));
    const sampleNegative = insights.common_negative_feedback
      .slice(0, 10)
      .map((r) => r.review_text.slice(0, 260));

    const prompt = `
You are a senior customer experience strategist. Analyze ONLY the verified customer feedback statistics and review excerpts provided below. Do NOT invent metrics, percentages, or complaints not supported by the data.

Verified Aggregate Statistics (from ML Sentiment Model & SQLite):
- Total Reviews Analyzed: ${totals.total_reviews}
- Positive Reviews: ${totals.positive_reviews}
- Neutral Reviews: ${totals.neutral_reviews}
- Negative Reviews: ${totals.negative_reviews}
- Satisfaction Rate: ${totals.satisfaction_rate}%

Top Reported Complaints:
${JSON.stringify(analytics.top_complaints, null, 2)}

Aspect-Wise Sentiment Breakdown:
${JSON.stringify(analytics.aspect_breakdown, null, 2)}

Representative Negative Review Excerpts:
${JSON.stringify(sampleNegative, null, 2)}

Representative Positive Review Excerpts:
${JSON.stringify(samplePositive, null, 2)}
`.trim();

    try {
      const ai = new GoogleGenAI({
        apiKey,
        httpOptions: {
          headers: {
            "User-Agent": "aistudio-build",
          },
        },
      });

      const response = await ai.models.generateContent({
        model: GEMINI_MODEL,
        contents: prompt,
        config: {
          systemInstruction:
            "Produce a concise, evidence-grounded executive customer intelligence report strictly from the provided statistics and review excerpts. Never fabricate numbers.",
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              summary: {
                type: Type.STRING,
                description:
                  "A concise 3-4 sentence executive summary referencing the actual review counts and dominant themes.",
              },
              major_complaints: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description: "3 to 5 specific complaint findings grounded in the data.",
              },
              satisfaction_insights: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description:
                  "3 to 5 objective observations about drivers of customer satisfaction or neutrality.",
              },
              recommendations: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description:
                  "4 to 6 concrete, prioritized business improvement actions tied directly to the findings.",
              },
            },
            required: [
              "summary",
              "major_complaints",
              "satisfaction_insights",
              "recommendations",
            ],
          },
        },
      });

      const rawText = (response.text || "").trim();
      const parsed = JSON.parse(rawText) as {
        summary: string;
        major_complaints: string[];
        satisfaction_insights: string[];
        recommendations: string[];
      };

      const timestamp = new Date().toISOString();
      const insertStmt = db.prepare(`
        INSERT INTO ai_reports (
          summary, major_complaints, satisfaction_insights,
          recommendations, review_count_snapshot, model_used, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
      `);
      const result = insertStmt.run(
        String(parsed.summary || "").trim(),
        JSON.stringify(parsed.major_complaints || []),
        JSON.stringify(parsed.satisfaction_insights || []),
        JSON.stringify(parsed.recommendations || []),
        totals.total_reviews,
        GEMINI_MODEL,
        timestamp
      );

      res.json({
        report: {
          id: Number(result.lastInsertRowid),
          summary: String(parsed.summary || "").trim(),
          major_complaints: parsed.major_complaints || [],
          satisfaction_insights: parsed.satisfaction_insights || [],
          recommendations: parsed.recommendations || [],
          review_count_snapshot: totals.total_reviews,
          model_used: GEMINI_MODEL,
          created_at: timestamp,
        },
        grounded_totals: totals,
      });
    } catch (err) {
      res.status(502).json({
        error: `Failed to generate report from Google Gemini API: ${
          err instanceof Error ? err.message : String(err)
        }`,
      });
    }
  });

  // Frontend serving: Vite middleware in development, static dist in production
  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(PROJECT_ROOT, "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://0.0.0.0:${PORT}`);
    if (FLASK_BACKEND_URL) {
      console.log(`Proxying /api/* requests to Python Flask at ${FLASK_BACKEND_URL}`);
    }
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
