import { AlertTriangle, ArrowRight } from 'lucide-react';
import type { HealthResponse } from '../types/feedback';

interface ModelStatusBannerProps {
  health: HealthResponse | null;
  onOpenPipeline: () => void;
}

export function ModelStatusBanner({ health, onOpenPipeline }: ModelStatusBannerProps) {
  if (!health || health.model_loaded) {
    return null;
  }

  return (
    <div
      role="status"
      className="flex flex-col gap-3 rounded-xl border border-amber-200 bg-amber-50/70 px-5 py-4 sm:flex-row sm:items-center sm:justify-between"
    >
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" />
        <div className="space-y-1 text-sm">
          <p className="font-semibold text-slate-900">
            Trained Sentiment Model Unavailable
          </p>
          <p className="text-slate-700 leading-relaxed">
            {health.model_message ||
              'No trained scikit-learn Joblib model is loaded. Predictions and model accuracy metrics are never fabricated—run the offline training pipeline with the Amazon Fine Food Reviews dataset to enable live classification.'}
          </p>
        </div>
      </div>

      <button
        type="button"
        onClick={onOpenPipeline}
        className="inline-flex items-center gap-1.5 self-start sm:self-center rounded-lg border border-amber-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-900 transition-colors hover:bg-amber-50 whitespace-nowrap shrink-0"
      >
        <span>Setup & Training Guide</span>
        <ArrowRight className="h-3.5 w-3.5" />
      </button>
    </div>
  );
}
