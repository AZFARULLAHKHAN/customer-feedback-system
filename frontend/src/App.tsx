import { useCallback, useEffect, useState } from 'react';
import { ModelStatusBanner } from './components/ModelStatusBanner';
import { Sidebar } from './components/Sidebar';
import { TopBar } from './components/TopBar';
import { AIReportPage } from './pages/AIReportPage';
import { BulkAnalysisPage } from './pages/BulkAnalysisPage';
import { CustomerInsightsPage } from './pages/CustomerInsightsPage';
import { DashboardPage } from './pages/DashboardPage';
import { PipelineStatusPage } from './pages/PipelineStatusPage';
import { ReviewAnalysisPage } from './pages/ReviewAnalysisPage';
import {
  fetchDashboard,
  fetchHealth,
  fetchInsights,
  fetchReports,
} from './services/api';
import type {
  AIReport,
  DashboardResponse,
  HealthResponse,
  InsightsResponse,
  NavSection,
} from './types/feedback';

export default function App() {
  const [activeSection, setActiveSection] = useState<NavSection>('dashboard');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [dashboard, setDashboard] = useState<DashboardResponse | null>(null);
  const [insights, setInsights] = useState<InsightsResponse | null>(null);
  const [reports, setReports] = useState<AIReport[]>([]);

  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadWorkspaceData = useCallback(async (isRefresh = false) => {
    if (isRefresh) {
      setRefreshing(true);
    } else {
      setLoading(true);
    }
    setError(null);

    try {
      const [healthData, dashboardData, insightsData, reportsData] = await Promise.all([
        fetchHealth(),
        fetchDashboard(),
        fetchInsights(),
        fetchReports(),
      ]);
      setHealth(healthData);
      setDashboard(dashboardData);
      setInsights(insightsData);
      setReports(reportsData.reports);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to connect to the Customer Feedback Intelligence API.'
      );
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void loadWorkspaceData(false);
  }, [loadWorkspaceData]);

  const handlePrimaryAction = () => {
    if (activeSection === 'analyze') {
      setActiveSection('bulk');
    } else if (activeSection === 'reports') {
      setActiveSection('pipeline');
    } else {
      setActiveSection('analyze');
    }
  };

  const handleReportGenerated = (newReport: AIReport) => {
    setReports((prev) => [newReport, ...prev.filter((r) => r.id !== newReport.id)]);
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <Sidebar
        activeSection={activeSection}
        onSelectSection={setActiveSection}
        modelLoaded={Boolean(health?.model_loaded)}
        modelName={health?.model_name ?? null}
        totalReviews={dashboard?.totals.total_reviews ?? 0}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="flex min-h-screen flex-col lg:pl-64">
        <TopBar
          activeSection={activeSection}
          onOpenMobile={() => setMobileMenuOpen(true)}
          onRefresh={() => void loadWorkspaceData(true)}
          isRefreshing={refreshing}
          onPrimaryAction={handlePrimaryAction}
        />

        <main className="mx-auto w-full max-w-[1320px] flex-1 space-y-6 px-4 py-6 sm:px-6 lg:px-8">
          {activeSection !== 'pipeline' && (
            <ModelStatusBanner
              health={health}
              onOpenPipeline={() => setActiveSection('pipeline')}
            />
          )}

          {activeSection === 'dashboard' && (
            <DashboardPage
              data={dashboard}
              loading={loading}
              error={error}
              onNavigate={setActiveSection}
            />
          )}

          {activeSection === 'analyze' && (
            <ReviewAnalysisPage
              health={health}
              onAnalysisComplete={() => void loadWorkspaceData(true)}
              onNavigate={setActiveSection}
            />
          )}

          {activeSection === 'bulk' && (
            <BulkAnalysisPage
              health={health}
              onAnalysisComplete={() => void loadWorkspaceData(true)}
              onNavigate={setActiveSection}
            />
          )}

          {activeSection === 'insights' && (
            <CustomerInsightsPage
              data={insights}
              loading={loading}
              error={error}
              onNavigate={setActiveSection}
            />
          )}

          {activeSection === 'reports' && (
            <AIReportPage
              health={health}
              dashboard={dashboard}
              reports={reports}
              onReportGenerated={handleReportGenerated}
              onNavigate={setActiveSection}
            />
          )}

          {activeSection === 'pipeline' && <PipelineStatusPage health={health} />}
        </main>
      </div>
    </div>
  );
}
