import { useState } from 'react';
import { AlertCircle, Download, FileText, Loader2 } from 'lucide-react';
import { ApiError, generateAiReport } from '../services/api';
import type { AIReport, DashboardResponse, HealthResponse, NavSection } from '../types/feedback';

interface AIReportPageProps {
  health: HealthResponse | null;
  dashboard: DashboardResponse | null;
  reports: AIReport[];
  onReportGenerated: (report: AIReport) => void;
  onNavigate: (section: NavSection) => void;
}

function formatDateTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString('en-US', {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function AIReportPage({
  health,
  dashboard,
  reports,
  onReportGenerated,
  onNavigate,
}: AIReportPageProps) {
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedReportId, setSelectedReportId] = useState<number | null>(null);

  const totalReviews = dashboard?.totals.total_reviews ?? 0;
  const activeReport =
    reports.find((r) => r.id === selectedReportId) ?? reports[0] ?? null;

  const handleGenerate = async () => {
    setGenerating(true);
    setError(null);
    try {
      const response = await generateAiReport();
      onReportGenerated(response.report);
      setSelectedReportId(response.report.id);
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError(err instanceof Error ? err.message : 'Failed to generate AI report.');
      }
    } finally {
      setGenerating(false);
    }
  };

  const handleExportMarkdown = () => {
    if (!activeReport) return;
    const lines = [
      '# Customer Feedback Executive Intelligence Report',
      '',
      `- Generated: ${activeReport.created_at}`,
      `- Grounded Reviews Analyzed: ${activeReport.review_count_snapshot}`,
      `- Generative Model: ${activeReport.model_used}`,
      '',
      '## 1. Customer Feedback Summary',
      activeReport.summary,
      '',
      '## 2. Major Customer Complaints',
      ...activeReport.major_complaints.map((item) => `- ${item}`),
      '',
      '## 3. Customer Satisfaction Insights',
      ...activeReport.satisfaction_insights.map((item) => `- ${item}`),
      '',
      '## 4. Business Improvement Recommendations',
      ...activeReport.recommendations.map((item, idx) => `${idx + 1}. ${item}`),
      '',
    ];

    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `customer_feedback_report_${activeReport.id}.md`;
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-900">
            AI Executive Report Generation
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Synthesize verified ML sentiment statistics and customer feedback excerpts into an
            actionable business briefing using the Google Gemini API on the backend.
          </p>
        </div>

        <div className="flex items-center gap-3 shrink-0">
          {activeReport && (
            <button
              type="button"
              onClick={handleExportMarkdown}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 whitespace-nowrap"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Export Markdown</span>
            </button>
          )}

          <button
            type="button"
            onClick={handleGenerate}
            disabled={generating || totalReviews === 0}
            className="inline-flex items-center gap-2 rounded-lg bg-violet-600 px-5 py-2.5 text-xs font-medium text-white transition-colors hover:bg-violet-700 disabled:cursor-not-allowed disabled:opacity-60 whitespace-nowrap"
          >
            {generating ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span>Generating Report...</span>
              </>
            ) : (
              <span>Generate AI Report</span>
            )}
          </button>
        </div>
      </div>

      {/* Transparency note separating ML vs Generative AI */}
      <section className="rounded-xl border border-slate-200 bg-white px-6 py-4 text-xs text-slate-600 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <p className="leading-relaxed">
          <strong className="font-semibold text-slate-900">Methodology Boundary:</strong>{' '}
          Sentiment counts and complaint frequencies come strictly from the scikit-learn ML model
          and SQLite records. Google Gemini is invoked server-side exclusively to summarize those
          verified aggregates and recommend business actions.
        </p>
        <div className="flex items-center gap-4 shrink-0 text-slate-500">
          <span>
            Reviews in DB:{' '}
            <strong className="font-mono tabular-nums text-slate-900">
              {totalReviews.toLocaleString()}
            </strong>
          </span>
          <span aria-hidden="true">·</span>
          <span>
            Gemini Backend:{' '}
            <strong
              className={
                health?.gemini_configured ? 'text-emerald-700' : 'text-amber-700'
              }
            >
              {health?.gemini_configured ? 'Configured' : 'Key Required'}
            </strong>
          </span>
        </div>
      </section>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-red-200 bg-red-50/70 p-4 text-sm text-red-800 flex items-start gap-2.5"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-700" />
          <p>{error}</p>
        </div>
      )}

      {totalReviews === 0 && !activeReport ? (
        <div className="flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-white px-6 py-12 text-center">
          <div className="mb-4 flex h-11 w-11 items-center justify-center rounded-lg bg-slate-100 text-slate-500">
            <FileText className="h-5 w-5" />
          </div>
          <h2 className="font-display text-base font-semibold text-slate-900">
            Analyze reviews before generating an executive report
          </h2>
          <p className="mt-1.5 max-w-md text-sm text-slate-600 leading-relaxed">
            AI reports are never fabricated from empty data. Once customer reviews have been
            classified by the ML model and stored in SQLite, click Generate AI Report to create a
            grounded Gemini briefing.
          </p>
          <div className="mt-5 flex flex-wrap gap-3">
            <button
              type="button"
              onClick={() => onNavigate('analyze')}
              className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-700"
            >
              Analyze Single Review
            </button>
            <button
              type="button"
              onClick={() => onNavigate('bulk')}
              className="rounded-lg border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Upload CSV Batch
            </button>
          </div>
        </div>
      ) : activeReport ? (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Main report document */}
          <article className="rounded-xl border border-slate-200 bg-white p-6 sm:p-8 space-y-8 lg:col-span-8">
            <header className="border-b border-slate-200 pb-5">
              <p className="text-xs text-slate-500">
                Generated {formatDateTime(activeReport.created_at)} · Grounded on{' '}
                <span className="font-mono tabular-nums">
                  {activeReport.review_count_snapshot.toLocaleString()}
                </span>{' '}
                analyzed reviews · {activeReport.model_used}
              </p>
              <h2 className="mt-2 font-display text-xl font-bold text-slate-900">
                Customer Feedback Executive Briefing
              </h2>
            </header>

            <section className="space-y-2">
              <h3 className="font-display text-base font-semibold text-slate-900">
                01. Customer Feedback Summary
              </h3>
              <p className="text-sm text-slate-700 leading-relaxed">{activeReport.summary}</p>
            </section>

            <section className="space-y-3 border-t border-slate-200 pt-6">
              <h3 className="font-display text-base font-semibold text-slate-900">
                02. Major Customer Complaints
              </h3>
              <ul className="space-y-2 text-sm text-slate-700 list-disc pl-5">
                {activeReport.major_complaints.map((item, idx) => (
                  <li key={idx} className="leading-relaxed">
                    {item}
                  </li>
                ))}
              </ul>
            </section>

            <section className="space-y-3 border-t border-slate-200 pt-6">
              <h3 className="font-display text-base font-semibold text-slate-900">
                03. Customer Satisfaction Insights
              </h3>
              <ul className="space-y-2 text-sm text-slate-700 list-disc pl-5">
                {activeReport.satisfaction_insights.map((item, idx) => (
                  <li key={idx} className="leading-relaxed">
                    {item}
                  </li>
                ))}
              </ul>
            </section>

            <section className="space-y-3 border-t border-slate-200 pt-6">
              <h3 className="font-display text-base font-semibold text-slate-900">
                04. Business Improvement Recommendations
              </h3>
              <ol className="space-y-2.5 text-sm text-slate-700 list-decimal pl-5">
                {activeReport.recommendations.map((item, idx) => (
                  <li key={idx} className="leading-relaxed">
                    {item}
                  </li>
                ))}
              </ol>
            </section>
          </article>

          {/* Report history sidebar */}
          <aside className="rounded-xl border border-slate-200 bg-white lg:col-span-4 self-start">
            <div className="border-b border-slate-200 px-5 py-4">
              <h3 className="font-display text-sm font-semibold text-slate-900">
                Report History
              </h3>
              <p className="mt-0.5 text-xs text-slate-500">
                Saved Gemini briefings in SQLite
              </p>
            </div>
            <ul className="divide-y divide-slate-200">
              {reports.map((rep) => {
                const isSelected = rep.id === activeReport.id;
                return (
                  <li key={rep.id}>
                    <button
                      type="button"
                      onClick={() => setSelectedReportId(rep.id)}
                      className={`w-full px-5 py-3.5 text-left transition-colors ${
                        isSelected ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                      }`}
                    >
                      <p className="text-xs font-semibold text-slate-900">
                        Report #{rep.id}
                      </p>
                      <p className="mt-0.5 font-mono text-xs tabular-nums text-slate-500">
                        {formatDateTime(rep.created_at)} ·{' '}
                        {rep.review_count_snapshot.toLocaleString()} reviews
                      </p>
                    </button>
                  </li>
                );
              })}
            </ul>
          </aside>
        </div>
      ) : (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center">
          <p className="text-sm text-slate-600">
            You have{' '}
            <strong className="font-mono tabular-nums text-slate-900">
              {totalReviews.toLocaleString()}
            </strong>{' '}
            analyzed reviews stored in SQLite. Click <strong>Generate AI Report</strong> above to
            synthesize your first executive briefing.
          </p>
        </div>
      )}
    </div>
  );
}
