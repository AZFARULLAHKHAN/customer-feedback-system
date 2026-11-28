import {
  BarChart3,
  Cpu,
  FileSpreadsheet,
  FileText,
  Layers,
  MessageSquareText,
  X,
} from 'lucide-react';
import type { NavSection } from '../types/feedback';

interface SidebarProps {
  activeSection: NavSection;
  onSelectSection: (section: NavSection) => void;
  modelLoaded: boolean;
  modelName: string | null;
  totalReviews: number;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const NAV_ITEMS: Array<{
  id: NavSection;
  label: string;
  icon: typeof BarChart3;
}> = [
  { id: 'dashboard', label: 'Dashboard', icon: BarChart3 },
  { id: 'analyze', label: 'Review Analysis', icon: MessageSquareText },
  { id: 'bulk', label: 'Bulk CSV Analysis', icon: FileSpreadsheet },
  { id: 'insights', label: 'Customer Insights', icon: Layers },
  { id: 'reports', label: 'AI Reports', icon: FileText },
  { id: 'pipeline', label: 'ML Pipeline', icon: Cpu },
];

export function Sidebar({
  activeSection,
  onSelectSection,
  modelLoaded,
  modelName,
  totalReviews,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  const handleSelect = (id: NavSection) => {
    onSelectSection(id);
    onCloseMobile();
  };

  const navContent = (
    <div className="flex h-full flex-col bg-white border-r border-slate-200">
      <div className="flex h-16 items-center justify-between px-6 border-b border-slate-200">
        <button
          type="button"
          onClick={() => handleSelect('dashboard')}
          className="flex items-center gap-2.5 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 rounded-md"
        >
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-slate-900 text-white font-display text-sm font-bold tracking-tight">
            FI
          </span>
          <span className="font-display text-sm font-bold tracking-tight text-slate-900 whitespace-nowrap">
            Feedback Intelligence
          </span>
        </button>

        <button
          type="button"
          onClick={onCloseMobile}
          aria-label="Close navigation menu"
          className="lg:hidden rounded-md p-2 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto px-4 py-5" aria-label="Main navigation">
        <p className="px-3 pb-2 text-xs font-medium text-slate-500">Workspace</p>
        <ul className="space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeSection === item.id;
            return (
              <li key={item.id}>
                <button
                  type="button"
                  onClick={() => handleSelect(item.id)}
                  className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
                    isActive
                      ? 'bg-blue-50 text-blue-700'
                      : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                  }`}
                >
                  <Icon
                    className={`h-4 w-4 shrink-0 ${
                      isActive ? 'text-blue-600' : 'text-slate-400'
                    }`}
                  />
                  <span>{item.label}</span>
                </button>
              </li>
            );
          })}
        </ul>
      </nav>

      <div className="border-t border-slate-200 px-6 py-4 space-y-2 text-xs">
        <div className="flex items-center justify-between text-slate-600">
          <span>ML Model</span>
          <span
            className={`font-medium ${
              modelLoaded ? 'text-emerald-700' : 'text-amber-700'
            }`}
          >
            {modelLoaded ? modelName || 'Loaded' : 'Not loaded'}
          </span>
        </div>
        <div className="flex items-center justify-between text-slate-600">
          <span>Stored Reviews</span>
          <span className="font-mono tabular-nums font-medium text-slate-900">
            {totalReviews.toLocaleString()}
          </span>
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop sidebar */}
      <aside className="hidden lg:fixed lg:inset-y-0 lg:left-0 lg:z-30 lg:block lg:w-64">
        {navContent}
      </aside>

      {/* Mobile slide-over drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="fixed inset-y-0 left-0 z-50 w-72 max-w-[85vw]">
            {navContent}
          </aside>
        </div>
      )}
    </>
  );
}
