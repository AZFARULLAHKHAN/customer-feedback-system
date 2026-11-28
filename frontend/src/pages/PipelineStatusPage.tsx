import { useState } from 'react';
import { Check, Copy, Cpu } from 'lucide-react';
import type { HealthResponse } from '../types/feedback';

interface PipelineStatusPageProps {
  health: HealthResponse | null;
}

const SETUP_STEPS = [
  {
    step: '01',
    title: 'Download the Amazon Fine Food Reviews Dataset',
    description:
      'Download Reviews.csv from Kaggle (snap/amazon-fine-food-reviews) and place it inside backend/data/Reviews.csv. The training pipeline reads the Score (1-5) and Text columns.',
    command: '# Save Kaggle dataset file at:\nbackend/data/Reviews.csv',
  },
  {
    step: '02',
    title: 'Install Python ML & Flask Dependencies',
    description:
      'Create a Python virtual environment and install Flask, Pandas, NumPy, Scikit-learn, NLTK, Joblib, and the Google GenAI SDK.',
    command:
      'python3 -m venv venv\nsource venv/bin/activate   # Windows: venv\\Scripts\\activate\npip install -r requirements.txt',
  },
  {
    step: '03',
    title: 'Run the Offline Training & Evaluation Pipeline',
    description:
      'Trains Multinomial Naive Bayes, Logistic Regression, and Linear SVM on an 80:20 stratified split using TF-IDF, prints real Accuracy / Precision / Recall / Macro F1 / Confusion Matrix, and saves the best model via Joblib.',
    command:
      'python backend/training/train_model.py --dataset backend/data/Reviews.csv\n# Optional faster run for demos:\npython backend/training/train_model.py --dataset backend/data/Reviews.csv --sample-size 50000',
  },
  {
    step: '04',
    title: 'Start the Flask REST API & Connect the Frontend',
    description:
      'Launch backend/app.py on port 5000, then run the React frontend pointed at Flask so live single-review, CSV bulk analysis, SQLite storage, and Gemini reports operate end-to-end.',
    command:
      '# Terminal 1 — Python Flask REST API\npython backend/app.py\n\n# Terminal 2 — React Frontend connected to Flask\nFLASK_BACKEND_URL=http://127.0.0.1:5000 npm run dev',
  },
];

export function PipelineStatusPage({ health }: PipelineStatusPageProps) {
  const [copiedIndex, setCopiedIndex] = useState<string | null>(null);
  const metadata = health?.model_metadata ?? null;

  const handleCopy = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedIndex(key);
      setTimeout(() => setCopiedIndex(null), 1800);
    } catch {
      // Clipboard API unavailable in restricted iframe
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-1">
        <h1 className="font-display text-2xl font-bold tracking-tight text-slate-900">
          ML Training Pipeline & Model Evaluation
        </h1>
        <p className="text-sm text-slate-600">
          Transparent inspection of the offline scikit-learn training artifacts, real held-out test
          metrics, and local Flask runtime setup.
        </p>
      </div>

      {/* Live system diagnostics */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <p className="text-xs font-medium text-slate-500">Trained Model Artifact</p>
          <p
            className={`mt-2 font-display text-lg font-semibold ${
              health?.model_loaded ? 'text-emerald-700' : 'text-amber-700'
            }`}
          >
            {health?.model_loaded ? health.model_name : 'Unavailable'}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {health?.model_loaded
              ? 'Loaded from backend/models/'
              : 'Run backend/training/train_model.py'}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <p className="text-xs font-medium text-slate-500">Confidence Probabilities</p>
          <p className="mt-2 font-display text-lg font-semibold text-slate-900">
            {health?.model_loaded
              ? health.supports_confidence
                ? 'Supported'
                : 'Not Supported'
              : 'Pending'}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Shown only if estimator exposes predict_proba
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <p className="text-xs font-medium text-slate-500">SQLite Persistence</p>
          <p className="mt-2 font-display text-lg font-semibold text-emerald-700">
            {health?.database_connected ? 'Connected' : 'Initializing'}
          </p>
          <p className="mt-1 font-mono text-xs text-slate-500">backend/database/feedback.db</p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <p className="text-xs font-medium text-slate-500">API Runtime Mode</p>
          <p className="mt-2 font-display text-lg font-semibold text-slate-900">
            {health?.backend === 'python-flask'
              ? 'Python Flask'
              : health?.model_loaded
                ? 'Active ML Runtime'
                : 'Bridge (No Model)'}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Gemini API: {health?.gemini_configured ? 'Ready' : 'Env key unset'}
          </p>
        </div>
      </section>

      {/* Real evaluation metrics ONLY when model_metadata.json exists */}
      {metadata ? (
        <div className="space-y-6">
          <section className="rounded-xl border border-slate-200 bg-white">
            <div className="border-b border-slate-200 px-6 py-4 flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h2 className="font-display text-base font-semibold text-slate-900">
                  Measured Model Comparison (80:20 Stratified Split)
                </h2>
                <p className="mt-0.5 text-xs text-slate-500">
                  Dataset: {metadata.dataset_file} · Total:{' '}
                  <span className="font-mono tabular-nums">
                    {metadata.total_samples.toLocaleString()}
                  </span>{' '}
                  · Train:{' '}
                  <span className="font-mono tabular-nums">
                    {metadata.train_samples.toLocaleString()}
                  </span>{' '}
                  · Test:{' '}
                  <span className="font-mono tabular-nums">
                    {metadata.test_samples.toLocaleString()}
                  </span>{' '}
                  · TF-IDF Features:{' '}
                  <span className="font-mono tabular-nums">
                    {metadata.vocabulary_size.toLocaleString()}
                  </span>
                </p>
              </div>
              <p className="text-xs font-medium text-blue-700">
                Selected: {metadata.best_model_name}
              </p>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                    <th className="px-6 py-3">Classifier</th>
                    <th className="px-4 py-3 text-right whitespace-nowrap">Accuracy</th>
                    <th className="px-4 py-3 text-right whitespace-nowrap">Macro Precision</th>
                    <th className="px-4 py-3 text-right whitespace-nowrap">Macro Recall</th>
                    <th className="px-4 py-3 text-right whitespace-nowrap">Macro F1</th>
                    <th className="px-6 py-3 text-right whitespace-nowrap">Confidence</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {metadata.model_comparison.map((ev) => {
                    const isBest = ev.model_name === metadata.best_model_name;
                    return (
                      <tr
                        key={ev.model_name}
                        className={isBest ? 'bg-blue-50/40' : 'hover:bg-slate-50/60'}
                      >
                        <td className="px-6 py-3.5 font-medium text-slate-900">
                          {ev.model_name}
                          {isBest && (
                            <span className="ml-2 text-xs font-semibold text-blue-700">
                              (Selected Best)
                            </span>
                          )}
                        </td>
                        <td className="px-4 py-3.5 text-right font-mono text-xs tabular-nums text-slate-800">
                          {(ev.accuracy * 100).toFixed(2)}%
                        </td>
                        <td className="px-4 py-3.5 text-right font-mono text-xs tabular-nums text-slate-800">
                          {(ev.precision_macro * 100).toFixed(2)}%
                        </td>
                        <td className="px-4 py-3.5 text-right font-mono text-xs tabular-nums text-slate-800">
                          {(ev.recall_macro * 100).toFixed(2)}%
                        </td>
                        <td className="px-4 py-3.5 text-right font-mono text-xs font-semibold tabular-nums text-slate-900">
                          {(ev.macro_f1 * 100).toFixed(2)}%
                        </td>
                        <td className="px-6 py-3.5 text-right text-xs text-slate-600">
                          {ev.supports_confidence ? 'Yes' : 'No'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Confusion Matrix for Best Model */}
          <section className="rounded-xl border border-slate-200 bg-white p-6">
            <h2 className="font-display text-base font-semibold text-slate-900">
              Confusion Matrix — {metadata.best_model_name}
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Rows represent actual ratings-derived sentiment; columns represent predicted class
            </p>

            <div className="mt-4 overflow-x-auto">
              <table className="w-full max-w-xl text-sm border border-slate-200">
                <thead>
                  <tr className="bg-slate-50 text-xs font-medium text-slate-600 border-b border-slate-200">
                    <th className="px-4 py-2.5 text-left">Actual \ Predicted</th>
                    {metadata.best_model_metrics.labels.map((label) => (
                      <th key={label} className="px-4 py-2.5 text-right">
                        {label}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {metadata.best_model_metrics.confusion_matrix.map((row, rIdx) => (
                    <tr key={metadata.best_model_metrics.labels[rIdx]}>
                      <td className="px-4 py-2.5 font-medium text-slate-900 bg-slate-50/40">
                        {metadata.best_model_metrics.labels[rIdx]}
                      </td>
                      {row.map((val, cIdx) => (
                        <td
                          key={cIdx}
                          className={`px-4 py-2.5 text-right font-mono text-xs tabular-nums ${
                            rIdx === cIdx
                              ? 'bg-emerald-50/70 font-semibold text-emerald-800'
                              : 'text-slate-700'
                          }`}
                        >
                          {val.toLocaleString()}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      ) : (
        <section className="rounded-xl border border-slate-200 bg-white p-6">
          <div className="flex items-start gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-slate-100 text-slate-600">
              <Cpu className="h-5 w-5" />
            </div>
            <div>
              <h2 className="font-display text-base font-semibold text-slate-900">
                No Measured Training Evaluation Found
              </h2>
              <p className="mt-1 text-sm text-slate-600 leading-relaxed max-w-3xl">
                Evaluation metrics (Accuracy, Precision, Recall, Macro F1-score, and Confusion
                Matrix) are loaded exclusively from{' '}
                <span className="font-mono text-xs text-slate-800">
                  backend/models/model_metadata.json
                </span>{' '}
                generated by <span className="font-mono text-xs text-slate-800">train_model.py</span>.
                No placeholder or fabricated scores are displayed prior to actual training.
              </p>
            </div>
          </div>
        </section>
      )}

      {/* Offline Training Pipeline Architecture & Setup Guide */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 space-y-6">
        <div>
          <h2 className="font-display text-base font-semibold text-slate-900">
            Offline Training Pipeline & Local Deployment Steps
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Keep ML training strictly decoupled from the live Flask web server using the scripts in{' '}
            <span className="font-mono text-slate-700">backend/training/</span>.
          </p>
        </div>

        <div className="divide-y divide-slate-200">
          {SETUP_STEPS.map((item) => (
            <div key={item.step} className="py-5 first:pt-0 last:pb-0 space-y-3">
              <div className="flex flex-col gap-1">
                <h3 className="font-display text-sm font-semibold text-slate-900">
                  {item.step}. {item.title}
                </h3>
                <p className="text-xs text-slate-600 leading-relaxed max-w-3xl">
                  {item.description}
                </p>
              </div>

              <div className="relative rounded-lg bg-slate-900 p-4 text-xs text-slate-100 font-mono overflow-x-auto">
                <pre className="pr-10 leading-relaxed">{item.command}</pre>
                <button
                  type="button"
                  onClick={() => handleCopy(item.step, item.command)}
                  aria-label={`Copy step ${item.step} commands`}
                  className="absolute right-3 top-3 rounded-md bg-slate-800 p-1.5 text-slate-300 hover:bg-slate-700 hover:text-white transition-colors"
                >
                  {copiedIndex === item.step ? (
                    <Check className="h-3.5 w-3.5 text-emerald-400" />
                  ) : (
                    <Copy className="h-3.5 w-3.5" />
                  )}
                </button>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
