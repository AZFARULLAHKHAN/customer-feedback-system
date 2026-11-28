export type SentimentLabel = 'Positive' | 'Neutral' | 'Negative';

export type NavSection =
  | 'dashboard'
  | 'analyze'
  | 'bulk'
  | 'insights'
  | 'reports'
  | 'pipeline';

export interface ClassificationClassMetrics {
  precision: number;
  recall: number;
  'f1-score': number;
  support: number;
}

export interface ModelEvaluation {
  model_name: string;
  accuracy: number;
  precision_macro: number;
  recall_macro: number;
  macro_f1: number;
  precision_weighted: number;
  recall_weighted: number;
  weighted_f1: number;
  labels: SentimentLabel[];
  confusion_matrix: number[][];
  classification_report: Record<string, ClassificationClassMetrics | number>;
  classification_report_text?: string;
  supports_confidence: boolean;
  test_samples: number;
}

export interface ModelMetadata {
  best_model_name: string;
  selection_criterion: string;
  supports_confidence: boolean;
  trained_at: string;
  dataset_file: string;
  total_samples: number;
  train_samples: number;
  test_samples: number;
  vocabulary_size: number;
  class_distribution: Record<string, number>;
  best_model_metrics: ModelEvaluation;
  model_comparison: ModelEvaluation[];
}

export interface HealthResponse {
  status: string;
  backend: string;
  database_connected: boolean;
  model_loaded: boolean;
  model_name: string | null;
  supports_confidence: boolean;
  model_metadata: ModelMetadata | null;
  model_message: string | null;
  gemini_configured: boolean;
}

export interface AnalyzedReview {
  id: number;
  review_text: string;
  cleaned_text: string;
  sentiment: SentimentLabel;
  confidence: number | null;
  model_name: string;
  aspects: string[];
  complaints: string[];
  source: string;
  created_at: string;
}

export interface DashboardTotals {
  total_reviews: number;
  positive_reviews: number;
  negative_reviews: number;
  neutral_reviews: number;
  satisfaction_rate: number | null;
}

export interface SentimentSlice {
  name: SentimentLabel;
  value: number;
}

export interface MonthlyTrendPoint {
  month: string;
  Positive: number;
  Neutral: number;
  Negative: number;
  total: number;
}

export interface ComplaintFrequency {
  complaint: string;
  count: number;
  share: number;
}

export interface AspectBreakdownItem {
  aspect: string;
  Positive: number;
  Neutral: number;
  Negative: number;
  total: number;
  positive_rate: number;
}

export interface DashboardResponse {
  totals: DashboardTotals;
  sentiment_distribution: SentimentSlice[];
  monthly_trends: MonthlyTrendPoint[];
  top_complaints: ComplaintFrequency[];
  aspect_breakdown: AspectBreakdownItem[];
  recent_reviews: AnalyzedReview[];
}

export interface ImprovementOpportunity {
  aspect: string;
  negative_count: number;
  total_mentions: number;
  negative_rate: number;
  priority: 'High' | 'Medium' | 'Low';
}

export interface AspectStrength {
  aspect: string;
  positive_count: number;
  total_mentions: number;
  positive_rate: number;
}

export interface InsightsResponse {
  totals: DashboardTotals;
  aspect_breakdown: AspectBreakdownItem[];
  top_complaints: ComplaintFrequency[];
  common_positive_feedback: AnalyzedReview[];
  common_negative_feedback: AnalyzedReview[];
  strengths: AspectStrength[];
  improvement_opportunities: ImprovementOpportunity[];
}

export interface AnalyzeSingleResponse {
  review: AnalyzedReview;
  supports_confidence: boolean;
}

export interface BulkAnalyzeResponse {
  filename: string;
  text_column: string;
  summary: {
    total: number;
    positive: number;
    neutral: number;
    negative: number;
  };
  supports_confidence: boolean;
  results: AnalyzedReview[];
}

export interface AIReport {
  id: number;
  summary: string;
  major_complaints: string[];
  satisfaction_insights: string[];
  recommendations: string[];
  review_count_snapshot: number;
  model_used: string;
  created_at: string;
}

export interface GenerateReportResponse {
  report: AIReport;
  grounded_totals: DashboardTotals;
}
