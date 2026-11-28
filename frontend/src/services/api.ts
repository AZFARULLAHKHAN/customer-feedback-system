import type {
  AIReport,
  AnalyzeSingleResponse,
  BulkAnalyzeResponse,
  DashboardResponse,
  GenerateReportResponse,
  HealthResponse,
  InsightsResponse,
} from '../types/feedback';

export class ApiError extends Error {
  status: number;
  code?: string;
  instructions?: string;

  constructor(message: string, status: number, code?: string, instructions?: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.instructions = instructions;
  }
}

async function handleJsonResponse<T>(response: Response): Promise<T> {
  let payload: Record<string, unknown> = {};
  try {
    payload = (await response.json()) as Record<string, unknown>;
  } catch {
    payload = {};
  }

  if (!response.ok) {
    const message =
      typeof payload.error === 'string'
        ? payload.error
        : `Request failed with status ${response.status}`;
    const code = typeof payload.code === 'string' ? payload.code : undefined;
    const instructions =
      typeof payload.instructions === 'string' ? payload.instructions : undefined;
    throw new ApiError(message, response.status, code, instructions);
  }

  return payload as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch('/api/health');
  return handleJsonResponse<HealthResponse>(res);
}

export async function fetchDashboard(): Promise<DashboardResponse> {
  const res = await fetch('/api/dashboard');
  return handleJsonResponse<DashboardResponse>(res);
}

export async function fetchInsights(): Promise<InsightsResponse> {
  const res = await fetch('/api/insights');
  return handleJsonResponse<InsightsResponse>(res);
}

export async function fetchReports(): Promise<{ reports: AIReport[] }> {
  const res = await fetch('/api/reports');
  return handleJsonResponse<{ reports: AIReport[] }>(res);
}

export async function analyzeSingleReview(reviewText: string): Promise<AnalyzeSingleResponse> {
  const res = await fetch('/api/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ review_text: reviewText }),
  });
  return handleJsonResponse<AnalyzeSingleResponse>(res);
}

export async function analyzeBulkCsv(file: File): Promise<BulkAnalyzeResponse> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch('/api/analyze-bulk', {
    method: 'POST',
    body: formData,
  });
  return handleJsonResponse<BulkAnalyzeResponse>(res);
}

export async function generateAiReport(): Promise<GenerateReportResponse> {
  const res = await fetch('/api/generate-report', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
  });
  return handleJsonResponse<GenerateReportResponse>(res);
}
