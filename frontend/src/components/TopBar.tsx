import { Menu, RefreshCw } from 'lucide-react';
import type { NavSection } from '../types/feedback';

interface TopBarProps {
  activeSection: NavSection;
  onOpenMobile: () => void;
  onRefresh: () => void;
  isRefreshing: boolean;
  onPrimaryAction: () => void;
}

const SECTION_LABELS: Record<NavSection, string> = {
  dashboard: 'Dashboard',
  analyze: 'Review Analysis',
  bulk: 'Bulk CSV Analysis',
  insights: 'Customer Insights',
  reports: 'AI Reports',
  pipeline: 'ML Pipeline',
};

export function TopBar({
  activeSection,
  onOpenMobile,
  onRefresh,
  isRefreshing,
  onPrimaryAction,
}: TopBarProps) {
  const actionLabel =
    activeSection === 'analyze'
      ? 'Upload CSV'
      : activeSection === 'reports'
        ? 'View Pipeline'
        : 'Analyze Review';

  return (
    <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-4 border-b border-slate-200 bg-white px-4 sm:px-6 lg:px-8">
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenMobile}
          aria-label="Open navigation menu"
          className="lg:hidden rounded-lg p-2 text-slate-600 hover:bg-slate-100 hover:text-slate-900"
        >
          <Menu className="h-5 w-5" />
        </button>

        <div className="flex items-center gap-2 text-sm min-w-0">
          <span className="hidden sm:inline text-slate-500 whitespace-nowrap">
            Customer Feedback Intelligence
          </span>
          <span className="hidden sm:inline text-slate-300" aria-hidden="true">
            /
          </span>
          <span className="font-display font-semibold text-slate-900 truncate">
            {SECTION_LABELS[activeSection]}
          </span>
        </div>
      </div>

      <div className="flex items-center gap-3 shrink-0">
        <button
          type="button"
          onClick={onRefresh}
          disabled={isRefreshing}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 hover:text-slate-900 disabled:opacity-60 whitespace-nowrap shrink-0"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${isRefreshing ? 'animate-spin' : ''}`} />
          <span>Refresh</span>
        </button>

        <button
          type="button"
          onClick={onPrimaryAction}
          className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-blue-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-2 whitespace-nowrap shrink-0"
        >
          {actionLabel}
        </button>
      </div>
    </header>
  );
}
