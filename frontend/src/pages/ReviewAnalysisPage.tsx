import { useState, type FormEvent } from 'react';
import { AlertCircle, CheckCircle2, Loader2, MinusCircle, Send, XCircle } from 'lucide-react';
import { analyzeSingleReview, ApiError } from '../services/api';
import type { AnalyzedReview, HealthResponse, NavSection, SentimentLabel } from '../types/feedback';

interface ReviewAnalysisPageProps {
  health: HealthResponse | null;
  onAnalysisComplete: () => void;
  onNavigate: (section: NavSection) => void;
}

const SAMPLE_REVIEWS = [
  {
    label: 'Positive — Quality & Value',
    text: 'The dark roast coffee beans arrived fresh with a rich aroma and balanced flavor. Delivery was fast and the price is very reasonable for the quality.',
  },
  {
    label: 'Negative — Packaging & Delivery',
    text: 'My order arrived four days late and the outer box was completely crushed. Two jars had broken seals and leaked inside the package. Customer service has not replied to my refund request.',
  },
  {
    label: 'Neutral — Mixed Experience',
    text: 'The snack bars taste decent and packaging was intact, though they feel slightly overpriced for the small portion size.',
  },
  {
    label: 'Negation Edge Case',
    text: 'The packaging was not damaged and shipping was not slow, but the product itself is definitely not fresh and does not taste good.',
  },
];

const SENTIMENT_STYLE: Record<
  SentimentLabel,
  { text: string; bg: string; border: string; icon: typeof CheckCircle2 }
> = {
  Positive: {
    text: 'text-emerald-700',
    bg: 'bg-emerald-50/70',
    border: 'border-emerald-200',
    icon: CheckCircle2,
  },
  Neutral: {
    text: 'text-amber-700',
    bg: 'bg-amber-50/70',
    border: 'border-amber-200',
    icon: MinusCircle,
  },
  Negative: {
    text: 'text-red-700',
    bg: 'bg-red-50/70',
    border: 'border-red-200',
    icon: XCircle,
  },
};

export function ReviewAnalysisPage({
  health,
  onAnalysisComplete,
  onNavigate,
}: ReviewAnalysisPageProps) {
  const [reviewText, setReviewText] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<{ message: string; instructions?: string } | null>(null);
  const [result, setResult] = useState<{
    review: AnalyzedReview;
    supportsConfidence: boolean;
  } | null>(null);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = reviewText.trim();
    if (trimmed.length < 3) {
      setError({ message: 'Please enter at least 3 characters of customer feedback.' });
      return;
    }

    setSubmitting(true);
    setError(null);

    try {
      const response = await analyzeSingleReview(trimmed);
      setResult({
        review: response.review,
        supportsConfidence: response.supports_confidence,
      });
      onAnalysisComplete();
    } catch (err) {
      if (err instanceof ApiError) {
        setError({ message: err.message, instructions: err.instructions });
      } else {
        setError({
          message: err instanceof Error ? err.message : 'Unexpected error analyzing review.',
        });
      }
    } finally {
      setSubmitting(false);
    }
  };

  const SentimentIcon = result ? SENTIMENT_STYLE[result.review.sentiment].icon : CheckCircle2;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-1">
        <h1 className="font-display text-2xl font-bold tracking-tight text-slate-900">
          Single Review Sentiment Analysis
        </h1>
        <p className="text-sm text-slate-600">
          Classify an individual customer review using the trained TF-IDF + scikit-learn model and
          extract mentioned product or service aspects.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Input panel */}
        <section className="rounded-xl border border-slate-200 bg-white p-6 lg:col-span-7">
          <form onSubmit={handleSubmit} className="space-y-5">
            <div>
              <div className="flex items-center justify-between">
                <label
                  htmlFor="review-input"
                  className="text-sm font-semibold text-slate-900"
                >
                  Customer Review Text
                </label>
                <span className="font-mono text-xs tabular-nums text-slate-500">
                  {reviewText.length.toLocaleString()} / 5,000
                </span>
              </div>

              <textarea
                id="review-input"
                rows={6}
                maxLength={5000}
                value={reviewText}
                onChange={(e) => setReviewText(e.target.value)}
                placeholder="Paste or type a customer review describing product quality, delivery, packaging, price, or customer service..."
                className="mt-2 w-full rounded-lg border border-slate-200 bg-white px-4 py-3 text-sm text-slate-900 placeholder:text-slate-400 leading-relaxed focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/20"
              />
            </div>

            {/* Quick sample loader */}
            <div className="space-y-2">
              <p className="text-xs font-medium text-slate-500">
                Try a sample review prompt:
              </p>
              <div className="flex flex-wrap gap-2">
                {SAMPLE_REVIEWS.map((sample) => (
                  <button
                    key={sample.label}
                    type="button"
                    onClick={() => {
                      setReviewText(sample.text);
                      setError(null);
                    }}
                    className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:border-slate-300 hover:bg-slate-100 whitespace-nowrap"
                  >
                    {sample.label}
                  </button>
                ))}
              </div>
            </div>

            {error && (
              <div
                role="alert"
                className="rounded-lg border border-red-200 bg-red-50/70 p-4 text-sm text-red-800"
              >
                <div className="flex items-start gap-2.5">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-700" />
                  <div className="space-y-1">
                    <p className="font-semibold text-red-900">{error.message}</p>
                    {error.instructions && (
                      <p className="text-xs text-red-800 leading-relaxed">
                        {error.instructions}
                      </p>
                    )}
                    {!health?.model_loaded && (
                      <button
                        type="button"
                        onClick={() => onNavigate('pipeline')}
                        className="mt-1 inline-block text-xs font-semibold text-blue-700 underline underline-offset-2 hover:text-blue-800"
                      >
                        Open ML Pipeline setup instructions
                      </button>
                    )}
                  </div>
                </div>
              </div>
            )}

            <div className="flex items-center justify-between border-t border-slate-200 pt-4">
              <button
                type="button"
                onClick={() => {
                  setReviewText('');
                  setError(null);
                  setResult(null);
                }}
                className="rounded-lg border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50"
              >
                Clear
              </button>

              <button
                type="submit"
                disabled={submitting || reviewText.trim().length === 0}
                className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-medium text-white transition-colors hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-60 whitespace-nowrap"
              >
                {submitting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>Analyzing...</span>
                  </>
                ) : (
                  <>
                    <Send className="h-4 w-4" />
                    <span>Analyze Review</span>
                  </>
                )}
              </button>
            </div>
          </form>
        </section>

        {/* Prediction output panel */}
        <section className="rounded-xl border border-slate-200 bg-white p-6 lg:col-span-5">
          <h2 className="font-display text-base font-semibold text-slate-900">
            Prediction Result
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Classifier output, aspect tags, and normalized NLP tokens
          </p>

          {!result ? (
            <div className="mt-6 flex flex-col items-start justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50/50 p-6 text-sm text-slate-600">
              <p className="font-medium text-slate-900">Ready for classification</p>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                Enter a review and click Analyze Review. When a trained scikit-learn model is
                active, predictions are persisted to SQLite and immediately reflected across the
                Dashboard and Customer Insights views.
              </p>
              <dl className="mt-4 w-full space-y-2 border-t border-slate-200 pt-4 text-xs">
                <div className="flex items-center justify-between">
                  <dt className="text-slate-500">Active Classifier</dt>
                  <dd className="font-medium text-slate-900">
                    {health?.model_loaded ? health.model_name : 'Unavailable'}
                  </dd>
                </div>
                <div className="flex items-center justify-between">
                  <dt className="text-slate-500">Confidence Scores</dt>
                  <dd className="font-medium text-slate-900">
                    {health?.model_loaded
                      ? health.supports_confidence
                        ? 'Supported (predict_proba)'
                        : 'Not emitted by model'
                      : 'Pending model load'}
                  </dd>
                </div>
              </dl>
            </div>
          ) : (
            <div className="mt-5 space-y-5">
              {/* Predicted sentiment readout */}
              <div
                className={`rounded-lg border p-4 ${SENTIMENT_STYLE[result.review.sentiment].border} ${SENTIMENT_STYLE[result.review.sentiment].bg}`}
              >
                <div className="flex items-center justify-between gap-4">
                  <div className="flex items-center gap-2.5">
                    <SentimentIcon
                      className={`h-5 w-5 ${SENTIMENT_STYLE[result.review.sentiment].text}`}
                    />
                    <div>
                      <p className="text-xs text-slate-600">Predicted Sentiment</p>
                      <p
                        className={`font-display text-xl font-bold ${SENTIMENT_STYLE[result.review.sentiment].text}`}
                      >
                        {result.review.sentiment}
                      </p>
                    </div>
                  </div>

                  {result.supportsConfidence && result.review.confidence !== null && (
                    <div className="text-right">
                      <p className="text-xs text-slate-600">Model Confidence</p>
                      <p className="font-mono text-xl font-semibold tabular-nums text-slate-900">
                        {(result.review.confidence * 100).toFixed(1)}%
                      </p>
                    </div>
                  )}
                </div>

                {!result.supportsConfidence && (
                  <p className="mt-2.5 text-xs text-slate-600">
                    Confidence probability is omitted because{' '}
                    <span className="font-medium text-slate-900">
                      {result.review.model_name}
                    </span>{' '}
                    does not natively expose calibrated class probabilities.
                  </p>
                )}
              </div>

              {/* Mentioned aspects */}
              <div className="border-t border-slate-200 pt-4">
                <p className="text-xs font-medium text-slate-500">Mentioned Aspects</p>
                <p className="mt-1.5 text-sm font-medium text-slate-900">
                  {result.review.aspects.length > 0
                    ? result.review.aspects.join(' · ')
                    : 'No specific operational aspect keywords detected'}
                </p>
              </div>

              {/* Complaints */}
              {result.review.complaints.length > 0 && (
                <div className="border-t border-slate-200 pt-4">
                  <p className="text-xs font-medium text-slate-500">Detected Complaint Themes</p>
                  <ul className="mt-1.5 space-y-1 text-sm text-red-700">
                    {result.review.complaints.map((comp) => (
                      <li key={comp}>{comp}</li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Preprocessed text transparency */}
              <div className="border-t border-slate-200 pt-4">
                <p className="text-xs font-medium text-slate-500">
                  Preprocessed NLP Input (Sent to TF-IDF)
                </p>
                <p className="mt-1.5 rounded-lg bg-slate-50 p-3 font-mono text-xs text-slate-700 leading-relaxed break-words">
                  {result.review.cleaned_text || '(empty after normalization)'}
                </p>
              </div>

              <div className="flex items-center justify-between border-t border-slate-200 pt-3 text-xs text-slate-500">
                <span>Model: {result.review.model_name}</span>
                <span className="font-mono tabular-nums">Record #{result.review.id}</span>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
