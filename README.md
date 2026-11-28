# AI-Powered Customer Feedback Intelligence System

An end-to-end, full-stack customer feedback analytics platform combining **classical Machine Learning (TF-IDF + Scikit-learn)**, **Natural Language Processing (NLTK)**, **SQLite persistence**, **Recharts visualizations**, and **Google Gemini API executive report generation**.

Designed with clean, modular, beginner-friendly code suitable for production prototypes and Artificial Intelligence internship external examinations.

---

## Core Capabilities

1. **Analytics Dashboard** — Total, Positive, Neutral, and Negative review KPIs, sentiment distribution pie chart, monthly sentiment trends, top reported customer complaints, overall satisfaction overview, and searchable recent reviews table.
2. **Single Review Analysis** — Real-time three-class sentiment classification (`Positive`, `Neutral`, `Negative`), business aspect extraction (`Product Quality`, `Delivery`, `Packaging`, `Price`, `Customer Service`), complaint theme tagging, preprocessed NLP token inspection, and conditional confidence display (shown **only** when supported by the selected classifier).
3. **Bulk CSV Review Analysis** — Client- and server-side CSV validation, batch sentiment classification, SQLite storage, interactive result filtering, sample CSV download, and sanitized CSV export.
4. **Customer Insights** — Aspect-wise sentiment stacked bar chart, ranked product/service improvement opportunities, recurring complaint breakdown, and positive vs. negative feedback excerpts.
5. **AI Executive Reports (Google Gemini API)** — Server-side Gemini integration grounded strictly on verified SQLite counts and analyzed review samples to produce an Executive Summary, Major Customer Complaints, Satisfaction Insights, and Business Recommendations (with Markdown export).
6. **Separated Offline ML Training Pipeline** — Trains and compares **Multinomial Naive Bayes**, **Logistic Regression**, and **Linear SVM** on the **Amazon Fine Food Reviews** dataset using an 80:20 stratified split, selects the best model by measured Macro F1-score, and exports artifacts via Joblib. No accuracy metrics or predictions are ever fabricated when a trained model is absent.

---

## Project Structure

```text
.
├── backend/
│   ├── app.py                     # Python Flask REST API server
│   ├── aspect_analyzer.py         # Transparent aspect & complaint keyword analyzer
│   ├── db.py                      # Parameterized SQLite persistence & analytics queries
│   ├── training/
│   │   ├── __init__.py
│   │   ├── preprocess.py          # Shared NLP preprocessing (HTML/URL, negation preservation, lemmatization)
│   │   ├── evaluate_model.py      # Accuracy, Precision, Recall, Macro F1, Confusion Matrix, Classification Report
│   │   └── train_model.py         # Offline TF-IDF + 3-model comparison & Joblib export
│   ├── models/                    # Generated Joblib artifacts (git-ignored)
│   ├── data/                      # Amazon Fine Food Reviews Reviews.csv (git-ignored)
│   └── database/                  # SQLite feedback.db created at runtime (git-ignored)
├── frontend/
│   ├── package.json               # Standalone React frontend manifest
│   ├── vite.config.ts             # Vite config with /api proxy to Flask (port 5000)
│   └── src/
│       ├── App.tsx                # Root responsive SaaS workspace layout
│       ├── types/feedback.ts      # TypeScript API & domain interfaces
│       ├── services/api.ts        # REST API client
│       ├── components/            # Sidebar, TopBar, ModelStatusBanner, EmptyDataState
│       └── pages/                 # Dashboard, ReviewAnalysis, BulkAnalysis, CustomerInsights, AIReport, PipelineStatus
├── src/                           # Root Vite entry bridge (zero duplication)
├── server.ts                      # Express + Vite server (port 3000; proxies to Flask when FLASK_BACKEND_URL is set)
├── requirements.txt               # Python backend & ML dependencies
├── .env.example                   # Environment variable template (never commit .env)
├── .gitignore
└── README.md
```

---

## Prerequisites

- **Python** 3.10 or higher
- **Node.js** 20 or higher (npm included)
- **Google Gemini API Key** (free or paid key from Google AI Studio, stored strictly in `.env`)

---

## Setup & Installation

### 1. Clone the Repository & Configure Environment Variables

```bash
git clone <your-repository-url>
cd <repository-folder>
cp .env.example .env
```

Edit `.env` and add your server-side Gemini API key:

```env
GEMINI_API_KEY="your_actual_gemini_api_key"
GEMINI_MODEL="gemini-4-hydrogen"
FLASK_HOST="127.0.0.1"
FLASK_PORT="5000"
```

> **Security Note:** Never commit `.env` to Git and never expose `GEMINI_API_KEY` in frontend code.

### 2. Install Python Backend & ML Dependencies

```bash
python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Install Frontend Dependencies

```bash
npm install
```

---

## Dataset Download Instructions

This project uses the **Amazon Fine Food Reviews** dataset (`Reviews.csv`) from Kaggle:

1. Visit: https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
2. Download and unzip the archive.
3. Move `Reviews.csv` into:
   ```text
   backend/data/Reviews.csv
   ```
4. Required columns used by `train_model.py`:
   - `Score` (1–2 mapped to `Negative`, 3 mapped to `Neutral`, 4–5 mapped to `Positive`)
   - `Text` (raw customer review text)

---

## Model Training Instructions

Keep training completely separate from the live web server. Run the offline training pipeline:

```bash
# Full dataset training
python backend/training/train_model.py --dataset backend/data/Reviews.csv

# Optional: faster stratified subsample for classroom/exam demos (e.g., 50,000 reviews)
python backend/training/train_model.py --dataset backend/data/Reviews.csv --sample-size 50000
```

What the pipeline performs:
1. Cleans HTML/URLs, converts to lowercase, expands negation contractions (`don't` -> `do not`), removes non-negation stopwords (preserving `not`, `no`, `never`, etc.), removes punctuation, and lemmatizes with WordNet (`backend/training/preprocess.py`).
2. Creates an **80:20 stratified train-test split**.
3. Fits a **TF-IDF Vectorizer** (unigrams + bigrams, sublinear TF) strictly on the training split.
4. Trains and evaluates **Multinomial Naive Bayes**, **Logistic Regression**, and **Linear SVM** using Accuracy, Macro Precision, Macro Recall, Macro F1-score, Confusion Matrix, and Classification Report (`backend/training/evaluate_model.py`).
5. Selects the highest Macro F1-score model and exports:
   - `backend/models/sentiment_model.joblib`
   - `backend/models/tfidf_vectorizer.joblib`
   - `backend/models/model_metadata.json`

---

## Running the Application Locally

### Terminal 1 — Start the Python Flask REST API

```bash
source venv/bin/activate        # On Windows: venv\Scripts\activate
python backend/app.py
```

Flask starts on `http://127.0.0.1:5000`.

### Terminal 2 — Start the React Frontend Connected to Flask

```bash
FLASK_BACKEND_URL=http://127.0.0.1:5000 npm run dev
```

Open **http://localhost:3000** in your browser.

*(Alternatively, you can run directly inside `frontend/` via `cd frontend && npm install && npm run dev`, which proxies `/api/*` to `http://127.0.0.1:5000`.)*

---

## REST API Documentation

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Returns backend mode, SQLite status, whether a trained ML model is loaded, actual `model_metadata.json` evaluation metrics (if trained), and Gemini configuration status. |
| `POST` | `/api/analyze` | Body: `{"review_text": "..."}`. Validates input, preprocesses with `preprocess.py`, predicts sentiment (`Positive` / `Neutral` / `Negative`), extracts aspects & complaints, stores in SQLite, and returns the result. Returns `503` if no trained model exists. |
| `POST` | `/api/analyze-bulk` | Multipart form upload (`file`: `.csv`, max 5 MB / 5,000 rows). Validates text column (`Text`, `review`, `review_text`, `feedback`, or `comment`), classifies all rows, persists to SQLite, and returns summary + row predictions. |
| `GET` | `/api/dashboard` | Returns real SQLite aggregates: totals, satisfaction rate, sentiment distribution, monthly trends, top complaints, aspect breakdown, and recent reviews. |
| `GET` | `/api/insights` | Returns aspect-wise sentiment counts, ranked improvement opportunities, recurring complaints, and positive/negative review samples. |
| `GET` | `/api/reviews` | Query params: `?sentiment=Positive|Neutral|Negative&limit=100`. Lists stored reviews newest-first. |
| `POST` | `/api/generate-report` | Sends verified SQLite aggregate metrics + representative review excerpts to Google Gemini API on the backend to generate an executive summary, major complaints, satisfaction insights, and business recommendations. |
| `GET` | `/api/sample-csv` | Downloads a ready-to-use sample CSV template for testing bulk uploads. |

---

## Screenshots

Add screenshots from your local demonstration here before pushing to GitHub:

1. **Analytics Dashboard** — `![Dashboard](docs/screenshots/dashboard.png)`
2. **Single Review Sentiment & Aspect Analysis** — `![Review Analysis](docs/screenshots/review-analysis.png)`
3. **Bulk CSV Upload & Export Table** — `![Bulk Analysis](docs/screenshots/bulk-analysis.png)`
4. **Customer Insights & Aspect Matrix** — `![Customer Insights](docs/screenshots/customer-insights.png)`
5. **Gemini AI Executive Report** — `![AI Executive Report](docs/screenshots/ai-report.png)`
6. **ML Training Pipeline & Evaluation Metrics** — `![ML Pipeline](docs/screenshots/ml-pipeline.png)`

---

## Integrity & Security Safeguards

- **Zero Fabricated Metrics**: Accuracy, F1-score, and Confusion Matrix are only displayed after running `train_model.py` on real labeled data.
- **Honest Confidence Display**: Confidence scores are rendered only when the selected scikit-learn model supports `predict_proba` (never faked for `LinearSVC`).
- **Server-Side API Keys**: `GEMINI_API_KEY` stays strictly in server environment variables.
- **Parameterized SQL**: All SQLite reads and writes use bound `?` parameters.
- **CSV Export Protection**: Exported cells neutralize leading formula characters (`=`, `+`, `-`, `@`).
