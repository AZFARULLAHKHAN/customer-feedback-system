import { useMemo, useRef, useState, type ChangeEvent } from 'react';
import Papa from 'papaparse';
import {
  AlertCircle,
  Download,
  FileSpreadsheet,
  Loader2,
  Search,
  Upload,
} from 'lucide-react';
import { analyzeBulkCsv, ApiError } from '../services/api';
import type {
  BulkAnalyzeResponse,
  HealthResponse,
  NavSection,
  SentimentLabel,
} from '../types/feedback';

interface BulkAnalysisPageProps {
  health: HealthResponse | null;
  onAnalysisComplete: () => void;
  onNavigate: (section: NavSection) => void;
}

const VALID_TEXT_HEADERS = new Set([
  'text',
  'review',
  'review_text',
  'feedback',
  'comment',
  'comments',
]);

const SENTIMENT_TEXT_CLASS: Record<SentimentLabel, string> = {
  Positive: 'text-emerald-700',
  Neutral: 'text-amber-700',
  Negative: 'text-red-700',
};

function sanitizeCsvCell(value: string): string {
  // Prevent CSV formula injection when opened in spreadsheet software
  const trimmed = value ?? '';
  if (/^[=+\-@\t\r]/.test(trimmed)) {
    return `'${trimmed}`;
  }
  return trimmed;
}

export function BulkAnalysisPage({
  health,
  onAnalysisComplete,
  onNavigate,
}: BulkAnalysisPageProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [validationInfo, setValidationInfo] = useState<{
    valid: boolean;
    rowCount?: number;
    textColumn?: string;
    message: string;
  } | null>(null);
  const [uploading, setUploading] = useState(false);
  const [apiError, setApiError] = useState<{ message: string; instructions?: string } | null>(
    null
  );
  const [bulkResult, setBulkResult] = useState<BulkAnalyzeResponse | null>(null);
  const [filterSentiment, setFilterSentiment] = useState<'All' | SentimentLabel>('All');
  const [searchTerm, setSearchTerm] = useState('');

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0] ?? null;
    setApiError(null);
    setBulkResult(null);

    if (!file) {
      setSelectedFile(null);
      setValidationInfo(null);
      return;
    }

    if (!file.name.toLowerCase().endsWith('.csv')) {
      setSelectedFile(null);
      setValidationInfo({
        valid: false,
        message: 'Only .csv files are supported. Please select a valid CSV file.',
      });
      return;
    }

    if (file.size > 5 * 1024 * 1024) {
      setSelectedFile(null);
      setValidationInfo({
        valid: false,
        message: 'File exceeds the 5 MB upload size limit.',
      });
      return;
    }

    setSelectedFile(file);

    // Client-side pre-validation before hitting POST /api/analyze-bulk
    Papa.parse<Record<string, string>>(file, {
      header: true,
      skipEmptyLines: true,
      complete: (parsed) => {
        const fields = parsed.meta.fields ?? [];
        const matchedColumn = fields.find((col) =>
          VALID_TEXT_HEADERS.has(col.trim().toLowerCase())
        );

        if (!matchedColumn) {
          setValidationInfo({
            valid: false,
            message:
              'Missing required text column. Include a header named Text, review, review_text, feedback, or comment.',
          });
          return;
        }

        const nonEmptyRows = parsed.data.filter(
          (row) => String(row[matchedColumn] ?? '').trim().length >= 3
        ).length;

        if (nonEmptyRows === 0) {
          setValidationInfo({
            valid: false,
            message: `Column '${matchedColumn}' was found, but contains no valid review text rows.`,
          });
          return;
        }

        if (nonEmptyRows > 5000) {
          setValidationInfo({
            valid: false,
            message: `Detected ${nonEmptyRows.toLocaleString()} rows, which exceeds the 5,000-row cap per batch.`,
          });
          return;
        }

        setValidationInfo({
          valid: true,
          rowCount: nonEmptyRows,
          textColumn: matchedColumn,
          message: `Validated ${nonEmptyRows.toLocaleString()} review rows in column '${matchedColumn}'. Ready to analyze.`,
        });
      },
      error: () => {
        setValidationInfo({
          valid: false,
          message: 'Could not read CSV file. Ensure it uses UTF-8 encoding and valid delimiters.',
        });
      },
    });
  };

  const handleAnalyzeBulk = async () => {
    if (!selectedFile || !validationInfo?.valid) return;
    setUploading(true);
    setApiError(null);

    try {
      const response = await analyzeBulkCsv(selectedFile);
      setBulkResult(response);
      onAnalysisComplete();
    } catch (err) {
      if (err instanceof ApiError) {
        setApiError({ message: err.message, instructions: err.instructions });
      } else {
        setApiError({
          message: err instanceof Error ? err.message : 'Bulk CSV analysis failed.',
        });
      }
    } finally {
      setUploading(false);
    }
  };

  const handleDownloadCsv = () => {
    if (!bulkResult || bulkResult.results.length === 0) return;

    const exportRows = bulkResult.results.map((item) => {
      const base: Record<string, string> = {
        review_text: sanitizeCsvCell(item.review_text),
        sentiment: item.sentiment,
      };
      if (bulkResult.supports_confidence) {
        base.confidence =
          item.confidence !== null ? (item.confidence * 100).toFixed(2) + '%' : '';
      }
      base.aspects = sanitizeCsvCell(item.aspects.join('; '));
      base.complaints = sanitizeCsvCell(item.complaints.join('; '));
      base.model_name = sanitizeCsvCell(item.model_name);
      base.created_at = item.created_at;
      return base;
    });

    const csv = Papa.unparse(exportRows);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `analyzed_${bulkResult.filename || 'reviews.csv'}`;
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
    URL.revokeObjectURL(url);
  };

  const filteredResults = useMemo(() => {
    if (!bulkResult) return [];
    const q = searchTerm.trim().toLowerCase();
    return bulkResult.results.filter((row) => {
      if (filterSentiment !== 'All' && row.sentiment !== filterSentiment) {
        return false;
      }
      if (!q) return true;
      return (
        row.review_text.toLowerCase().includes(q) ||
        row.aspects.some((a) => a.toLowerCase().includes(q))
      );
    });
  }, [bulkResult, filterSentiment, searchTerm]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-900">
            Bulk CSV Review Analysis
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Upload a CSV dataset of customer reviews to validate, classify sentiment in batch, store
            in SQLite, and export analyzed results.
          </p>
        </div>

        <a
          href="/api/sample-csv"
          download="sample_customer_reviews.csv"
          className="inline-flex items-center gap-2 self-start rounded-lg border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 hover:text-slate-900 whitespace-nowrap shrink-0"
        >
          <Download className="h-3.5 w-3.5" />
          <span>Download Sample CSV</span>
        </a>
      </div>

      {/* Upload & validation box */}
      <section className="rounded-xl border border-slate-200 bg-white p-6">
        <div className="flex flex-col gap-5 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-start gap-4">
            <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg bg-blue-50 text-blue-600">
              <FileSpreadsheet className="h-5 w-5" />
            </div>
            <div>
              <h2 className="font-display text-base font-semibold text-slate-900">
                Upload Customer Reviews CSV
              </h2>
              <p className="mt-1 text-xs text-slate-600 leading-relaxed">
                Required column: <span className="font-mono text-slate-800">Text</span>,{' '}
                <span className="font-mono text-slate-800">review</span>,{' '}
                <span className="font-mono text-slate-800">review_text</span>, or{' '}
                <span className="font-mono text-slate-800">feedback</span>. Optional column:{' '}
                <span className="font-mono text-slate-800">Date</span>. Max 5,000 rows / 5 MB.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3 shrink-0">
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              onChange={handleFileChange}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-800 transition-colors hover:bg-slate-50 whitespace-nowrap"
            >
              <Upload className="h-3.5 w-3.5" />
              <span>{selectedFile ? 'Change CSV File' : 'Select CSV File'}</span>
            </button>

            <button
              type="button"
              onClick={handleAnalyzeBulk}
              disabled={!selectedFile || !validationInfo?.valid || uploading}
              className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-5 py-2 text-xs font-medium text-white transition-colors hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-60 whitespace-nowrap"
            >
              {uploading ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  <span>Analyzing Batch...</span>
                </>
              ) : (
                <span>Run Bulk Analysis</span>
              )}
            </button>
          </div>
        </div>

        {/* File & client validation feedback */}
        {selectedFile && validationInfo && (
          <div
            className={`mt-5 rounded-lg border px-4 py-3 text-xs ${
              validationInfo.valid
                ? 'border-emerald-200 bg-emerald-50/60 text-emerald-900'
                : 'border-red-200 bg-red-50/60 text-red-900'
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold">{selectedFile.name}</span>
              <span className="font-mono tabular-nums text-slate-600">
                {(selectedFile.size / 1024).toFixed(1)} KB
              </span>
            </div>
            <p className="mt-1">{validationInfo.message}</p>
          </div>
        )}

        {!selectedFile && validationInfo && !validationInfo.valid && (
          <div className="mt-5 rounded-lg border border-red-200 bg-red-50/60 px-4 py-3 text-xs text-red-900">
            {validationInfo.message}
          </div>
        )}

        {/* API error response */}
        {apiError && (
          <div
            role="alert"
            className="mt-5 rounded-lg border border-red-200 bg-red-50/70 p-4 text-sm text-red-800"
          >
            <div className="flex items-start gap-2.5">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-700" />
              <div className="space-y-1">
                <p className="font-semibold text-red-900">{apiError.message}</p>
                {apiError.instructions && (
                  <p className="text-xs leading-relaxed">{apiError.instructions}</p>
                )}
                {!health?.model_loaded && (
                  <button
                    type="button"
                    onClick={() => onNavigate('pipeline')}
                    className="mt-1 inline-block text-xs font-semibold text-blue-700 underline underline-offset-2"
                  >
                    Open ML Pipeline setup instructions
                  </button>
                )}
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Results summary + table */}
      {bulkResult && (
        <div className="space-y-6">
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <p className="text-xs text-slate-500">Rows Analyzed</p>
              <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-slate-900">
                {bulkResult.summary.total.toLocaleString()}
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <p className="text-xs text-slate-500">Positive</p>
              <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-emerald-700">
                {bulkResult.summary.positive.toLocaleString()}
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <p className="text-xs text-slate-500">Neutral</p>
              <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-amber-700">
                {bulkResult.summary.neutral.toLocaleString()}
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <p className="text-xs text-slate-500">Negative</p>
              <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-red-700">
                {bulkResult.summary.negative.toLocaleString()}
              </p>
            </div>
          </div>

          <section className="rounded-xl border border-slate-200 bg-white">
            <div className="flex flex-col gap-4 border-b border-slate-200 p-6 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h2 className="font-display text-base font-semibold text-slate-900">
                  Analyzed Batch Results
                </h2>
                <p className="mt-0.5 text-xs text-slate-500">
                  Source file: {bulkResult.filename} · Text column: {bulkResult.text_column}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <div className="relative">
                  <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
                  <input
                    type="search"
                    value={searchTerm}
                    onChange={(e) => setSearchTerm(e.target.value)}
                    placeholder="Search batch..."
                    className="w-44 rounded-lg border border-slate-200 bg-white py-1.5 pl-8 pr-3 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
                  />
                </div>

                <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1">
                  {(['All', 'Positive', 'Neutral', 'Negative'] as const).map((tab) => (
                    <button
                      key={tab}
                      type="button"
                      onClick={() => setFilterSentiment(tab)}
                      className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
                        filterSentiment === tab
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {tab}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={handleDownloadCsv}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-violet-600 px-3.5 py-2 text-xs font-medium text-white transition-colors hover:bg-violet-700 whitespace-nowrap"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Download CSV</span>
                </button>
              </div>
            </div>

            <div className="max-h-[480px] overflow-auto">
              <table className="w-full text-left text-sm">
                <thead className="sticky top-0 bg-slate-50 text-xs font-medium text-slate-500 border-b border-slate-200">
                  <tr>
                    <th className="px-6 py-3">#</th>
                    <th className="px-4 py-3">Review Text</th>
                    <th className="px-4 py-3 whitespace-nowrap">Sentiment</th>
                    {bulkResult.supports_confidence && (
                      <th className="px-4 py-3 text-right whitespace-nowrap">Confidence</th>
                    )}
                    <th className="px-6 py-3 whitespace-nowrap">Aspects</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {filteredResults.map((row, idx) => (
                    <tr key={row.id ?? idx} className="hover:bg-slate-50/70">
                      <td className="px-6 py-3 font-mono text-xs tabular-nums text-slate-400">
                        {idx + 1}
                      </td>
                      <td className="max-w-lg px-4 py-3 text-slate-800">
                        <p className="line-clamp-2 leading-relaxed">{row.review_text}</p>
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap">
                        <span
                          className={`text-xs font-semibold ${SENTIMENT_TEXT_CLASS[row.sentiment]}`}
                        >
                          {row.sentiment}
                        </span>
                      </td>
                      {bulkResult.supports_confidence && (
                        <td className="px-4 py-3 text-right font-mono text-xs tabular-nums text-slate-700">
                          {row.confidence !== null
                            ? `${(row.confidence * 100).toFixed(1)}%`
                            : 'N/A'}
                        </td>
                      )}
                      <td className="px-6 py-3 text-xs text-slate-600">
                        {row.aspects.length > 0 ? row.aspects.join(' · ') : 'General'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
