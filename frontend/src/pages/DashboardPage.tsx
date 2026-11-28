import { useMemo, useState } from 'react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { BarChart3, Search } from 'lucide-react';
import { EmptyDataState } from '../components/EmptyDataState';
import type { DashboardResponse, NavSection, SentimentLabel } from '../types/feedback';

interface DashboardPageProps {
  data: DashboardResponse | null;
  loading: boolean;
  error: string | null;
  onNavigate: (section: NavSection) => void;
}

const SENTIMENT_COLORS: Record<SentimentLabel, string> = {
  Positive: '#16A34A',
  Neutral: '#D97706',
  Negative: '#DC2626',
};

const SENTIMENT_TEXT_CLASS: Record<SentimentLabel, string> = {
  Positive: 'text-emerald-700',
  Neutral: 'text-amber-700',
  Negative: 'text-red-700',
};

function formatDate(iso: string): string {
  if (!iso) return '—';
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return iso.slice(0, 10);
  return parsed.toLocaleDateString('en-US', {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  });
}

export function DashboardPage({ data, loading, error, onNavigate }: DashboardPageProps) {
  const [filterSentiment, setFilterSentiment] = useState<'All' | SentimentLabel>('All');
  const [searchQuery, setSearchQuery] = useState('');

  const filteredReviews = useMemo(() => {
    if (!data) return [];
    const q = searchQuery.trim().toLowerCase();
    return data.recent_reviews.filter((item) => {
      if (filterSentiment !== 'All' && item.sentiment !== filterSentiment) {
        return false;
      }
      if (!q) return true;
      return (
        item.review_text.toLowerCase().includes(q) ||
        item.aspects.some((a) => a.toLowerCase().includes(q)) ||
        item.complaints.some((c) => c.toLowerCase().includes(q))
      );
    });
  }, [data, filterSentiment, searchQuery]);

  if (loading && !data) {
    return (
      <div className="space-y-6">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {[0, 1, 2, 3].map((idx) => (
            <div
              key={idx}
              className="h-28 animate-pulse rounded-xl border border-slate-200 bg-white p-5"
            />
          ))}
        </div>
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="h-80 animate-pulse rounded-xl border border-slate-200 bg-white lg:col-span-5" />
          <div className="h-80 animate-pulse rounded-xl border border-slate-200 bg-white lg:col-span-7" />
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-xl border border-red-200 bg-red-50/70 p-6 text-sm text-red-800">
        <p className="font-semibold text-red-900">Unable to load dashboard analytics</p>
        <p className="mt-1">{error}</p>
      </div>
    );
  }

  const totals = data?.totals ?? {
    total_reviews: 0,
    positive_reviews: 0,
    neutral_reviews: 0,
    negative_reviews: 0,
    satisfaction_rate: null,
  };

  const hasReviews = totals.total_reviews > 0;
  const pct = (count: number) =>
    hasReviews ? `${((count / totals.total_reviews) * 100).toFixed(1)}%` : '—';

  const pieData = (data?.sentiment_distribution ?? []).filter((d) => d.value > 0);

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-1">
        <h1 className="font-display text-2xl font-bold tracking-tight text-slate-900">
          Customer Sentiment Overview
        </h1>
        <p className="text-sm text-slate-600">
          Live metrics aggregated directly from analyzed customer reviews stored in SQLite.
        </p>
      </div>

      {/* 4-column KPI strip */}
      <section
        aria-label="Key sentiment metrics"
        className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4"
      >
        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <p className="text-xs font-medium text-slate-500">Total Reviews Analyzed</p>
          <p className="mt-2 font-mono text-3xl font-semibold tabular-nums text-slate-900">
            {totals.total_reviews.toLocaleString()}
          </p>
          <p className="mt-2 text-xs text-slate-500">
            {hasReviews
              ? `Overall satisfaction ${totals.satisfaction_rate?.toFixed(1)}%`
              : 'Awaiting analyzed reviews'}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <p className="text-xs font-medium text-slate-500">Positive Reviews</p>
          <p className="mt-2 font-mono text-3xl font-semibold tabular-nums text-emerald-700">
            {totals.positive_reviews.toLocaleString()}
          </p>
          <p className="mt-2 text-xs text-slate-500 font-mono tabular-nums">
            Share of total: {pct(totals.positive_reviews)}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <p className="text-xs font-medium text-slate-500">Neutral Reviews</p>
          <p className="mt-2 font-mono text-3xl font-semibold tabular-nums text-amber-700">
            {totals.neutral_reviews.toLocaleString()}
          </p>
          <p className="mt-2 text-xs text-slate-500 font-mono tabular-nums">
            Share of total: {pct(totals.neutral_reviews)}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <p className="text-xs font-medium text-slate-500">Negative Reviews</p>
          <p className="mt-2 font-mono text-3xl font-semibold tabular-nums text-red-700">
            {totals.negative_reviews.toLocaleString()}
          </p>
          <p className="mt-2 text-xs text-slate-500 font-mono tabular-nums">
            Share of total: {pct(totals.negative_reviews)}
          </p>
        </div>
      </section>

      {!hasReviews ? (
        <EmptyDataState
          icon={<BarChart3 className="h-5 w-5" />}
          title="No customer reviews analyzed yet"
          description="Dashboard charts, monthly sentiment trends, and complaint breakdowns populate automatically from real ML predictions stored in SQLite. Train the model pipeline and analyze your first review or CSV batch."
          actionLabel="Analyze Single Review"
          onAction={() => onNavigate('analyze')}
          secondaryActionLabel="View ML Training Pipeline"
          onSecondaryAction={() => onNavigate('pipeline')}
        />
      ) : (
        <>
          {/* Satisfaction bar */}
          <section className="rounded-xl border border-slate-200 bg-white p-6">
            <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
              <div>
                <h2 className="font-display text-base font-semibold text-slate-900">
                  Overall Customer Satisfaction Overview
                </h2>
                <p className="mt-0.5 text-xs text-slate-500">
                  Proportion of Positive, Neutral, and Negative classifications across all{' '}
                  <span className="font-mono tabular-nums">
                    {totals.total_reviews.toLocaleString()}
                  </span>{' '}
                  stored records.
                </p>
              </div>
              <p className="font-mono text-lg font-semibold tabular-nums text-slate-900">
                {totals.satisfaction_rate !== null ? `${totals.satisfaction_rate.toFixed(1)}%` : '—'}{' '}
                <span className="font-sans text-xs font-normal text-slate-500">Positive</span>
              </p>
            </div>

            <div className="mt-4 flex h-3 w-full overflow-hidden rounded-full bg-slate-100">
              {totals.positive_reviews > 0 && (
                <div
                  style={{
                    width: `${(totals.positive_reviews / totals.total_reviews) * 100}%`,
                  }}
                  className="bg-emerald-600 transition-all"
                  title={`Positive: ${totals.positive_reviews}`}
                />
              )}
              {totals.neutral_reviews > 0 && (
                <div
                  style={{
                    width: `${(totals.neutral_reviews / totals.total_reviews) * 100}%`,
                  }}
                  className="bg-amber-500 transition-all"
                  title={`Neutral: ${totals.neutral_reviews}`}
                />
              )}
              {totals.negative_reviews > 0 && (
                <div
                  style={{
                    width: `${(totals.negative_reviews / totals.total_reviews) * 100}%`,
                  }}
                  className="bg-red-600 transition-all"
                  title={`Negative: ${totals.negative_reviews}`}
                />
              )}
            </div>

            <div className="mt-3 flex flex-wrap items-center gap-x-6 gap-y-1 text-xs text-slate-600">
              <span>
                Positive:{' '}
                <strong className="font-mono tabular-nums text-emerald-700">
                  {pct(totals.positive_reviews)}
                </strong>
              </span>
              <span>
                Neutral:{' '}
                <strong className="font-mono tabular-nums text-amber-700">
                  {pct(totals.neutral_reviews)}
                </strong>
              </span>
              <span>
                Negative:{' '}
                <strong className="font-mono tabular-nums text-red-700">
                  {pct(totals.negative_reviews)}
                </strong>
              </span>
            </div>
          </section>

          {/* Charts row 1: Sentiment Pie + Monthly Trends */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <section className="rounded-xl border border-slate-200 bg-white p-6 lg:col-span-5">
              <h2 className="font-display text-base font-semibold text-slate-900">
                Sentiment Distribution
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">
                Three-class ML classification breakdown
              </p>

              <div className="mt-4 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={pieData}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      innerRadius={58}
                      outerRadius={92}
                      paddingAngle={2}
                    >
                      {pieData.map((entry) => (
                        <Cell
                          key={entry.name}
                          fill={SENTIMENT_COLORS[entry.name]}
                          stroke="#ffffff"
                          strokeWidth={2}
                        />
                      ))}
                    </Pie>
                    <Tooltip
                      formatter={(value) => [Number(value).toLocaleString(), 'Reviews']}
                      contentStyle={{
                        borderRadius: '8px',
                        borderColor: '#e2e8f0',
                        fontSize: '12px',
                      }}
                    />
                  </PieChart>
                </ResponsiveContainer>
              </div>

              <div className="mt-2 grid grid-cols-3 divide-x divide-slate-200 border-t border-slate-200 pt-3 text-center">
                {(['Positive', 'Neutral', 'Negative'] as SentimentLabel[]).map((label) => {
                  const val =
                    data?.sentiment_distribution.find((d) => d.name === label)?.value ?? 0;
                  return (
                    <div key={label} className="px-2">
                      <p className={`text-xs font-medium ${SENTIMENT_TEXT_CLASS[label]}`}>
                        {label}
                      </p>
                      <p className="mt-0.5 font-mono text-sm font-semibold tabular-nums text-slate-900">
                        {val.toLocaleString()}
                      </p>
                    </div>
                  );
                })}
              </div>
            </section>

            <section className="rounded-xl border border-slate-200 bg-white p-6 lg:col-span-7">
              <h2 className="font-display text-base font-semibold text-slate-900">
                Monthly Sentiment Trends
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">
                Review volume by sentiment class grouped by analysis month
              </p>

              <div className="mt-4 h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart
                    data={data?.monthly_trends ?? []}
                    margin={{ top: 8, right: 12, left: -12, bottom: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis
                      dataKey="month"
                      tick={{ fontSize: 12, fill: '#64748b' }}
                      axisLine={{ stroke: '#e2e8f0' }}
                      tickLine={false}
                    />
                    <YAxis
                      allowDecimals={false}
                      tick={{ fontSize: 12, fill: '#64748b' }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      contentStyle={{
                        borderRadius: '8px',
                        borderColor: '#e2e8f0',
                        fontSize: '12px',
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="Positive"
                      stroke="#16A34A"
                      fill="#16A34A"
                      fillOpacity={0.14}
                      strokeWidth={2}
                    />
                    <Area
                      type="monotone"
                      dataKey="Neutral"
                      stroke="#D97706"
                      fill="#D97706"
                      fillOpacity={0.12}
                      strokeWidth={2}
                    />
                    <Area
                      type="monotone"
                      dataKey="Negative"
                      stroke="#DC2626"
                      fill="#DC2626"
                      fillOpacity={0.14}
                      strokeWidth={2}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>

          {/* Most Frequently Reported Complaints */}
          <section className="rounded-xl border border-slate-200 bg-white p-6">
            <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h2 className="font-display text-base font-semibold text-slate-900">
                  Most Frequently Reported Customer Complaints
                </h2>
                <p className="mt-0.5 text-xs text-slate-500">
                  Complaint categories extracted from Negative and issue-bearing reviews
                </p>
              </div>
              <button
                type="button"
                onClick={() => onNavigate('insights')}
                className="self-start text-xs font-medium text-blue-600 hover:text-blue-700 whitespace-nowrap"
              >
                Explore full insights
              </button>
            </div>

            {data && data.top_complaints.length > 0 ? (
              <div className="mt-5 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={data.top_complaints}
                    layout="vertical"
                    margin={{ top: 4, right: 24, left: 20, bottom: 4 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                    <XAxis
                      type="number"
                      allowDecimals={false}
                      tick={{ fontSize: 12, fill: '#64748b' }}
                      axisLine={{ stroke: '#e2e8f0' }}
                      tickLine={false}
                    />
                    <YAxis
                      type="category"
                      dataKey="complaint"
                      width={200}
                      tick={{ fontSize: 12, fill: '#334155' }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      formatter={(value) => [Number(value).toLocaleString(), 'Mentions']}
                      contentStyle={{
                        borderRadius: '8px',
                        borderColor: '#e2e8f0',
                        fontSize: '12px',
                      }}
                    />
                    <Bar dataKey="count" fill="#6D28D9" radius={[0, 6, 6, 0]} barSize={20} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p className="mt-4 text-sm text-slate-500">
                No negative complaint categories recorded yet.
              </p>
            )}
          </section>

          {/* Recent Analyzed Reviews Table */}
          <section className="rounded-xl border border-slate-200 bg-white">
            <div className="flex flex-col gap-4 border-b border-slate-200 p-6 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h2 className="font-display text-base font-semibold text-slate-900">
                  Recent Analyzed Reviews
                </h2>
                <p className="mt-0.5 text-xs text-slate-500">
                  Latest classifications persisted in SQLite
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <div className="relative">
                  <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
                  <input
                    type="search"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Filter reviews or aspects..."
                    className="w-56 rounded-lg border border-slate-200 bg-white py-1.5 pl-8 pr-3 text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none focus:ring-1 focus:ring-blue-600"
                  />
                </div>

                <div
                  role="tablist"
                  aria-label="Filter recent reviews by sentiment"
                  className="flex items-center gap-1 rounded-lg bg-slate-100 p-1"
                >
                  {(['All', 'Positive', 'Neutral', 'Negative'] as const).map((tab) => (
                    <button
                      key={tab}
                      type="button"
                      role="tab"
                      aria-selected={filterSentiment === tab}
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
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                    <th className="px-6 py-3">Review Excerpt</th>
                    <th className="px-4 py-3 whitespace-nowrap">Sentiment</th>
                    <th className="px-4 py-3 whitespace-nowrap">Aspects Mentioned</th>
                    <th className="px-4 py-3 text-right whitespace-nowrap">Confidence</th>
                    <th className="px-6 py-3 text-right whitespace-nowrap">Date</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {filteredReviews.length === 0 ? (
                    <tr>
                      <td colSpan={5} className="px-6 py-8 text-center text-sm text-slate-500">
                        No reviews match the current filter.
                      </td>
                    </tr>
                  ) : (
                    filteredReviews.map((row) => (
                      <tr key={row.id} className="hover:bg-slate-50/70 transition-colors">
                        <td className="max-w-md px-6 py-3.5 text-slate-800">
                          <p className="line-clamp-2 leading-relaxed">{row.review_text}</p>
                        </td>
                        <td className="px-4 py-3.5 whitespace-nowrap">
                          <span
                            className={`text-xs font-semibold ${SENTIMENT_TEXT_CLASS[row.sentiment]}`}
                          >
                            {row.sentiment}
                          </span>
                        </td>
                        <td className="px-4 py-3.5 text-xs text-slate-600">
                          {row.aspects.length > 0 ? row.aspects.join(' · ') : 'General'}
                        </td>
                        <td className="px-4 py-3.5 text-right font-mono text-xs tabular-nums text-slate-700 whitespace-nowrap">
                          {row.confidence !== null
                            ? `${(row.confidence * 100).toFixed(1)}%`
                            : 'N/A'}
                        </td>
                        <td className="px-6 py-3.5 text-right font-mono text-xs tabular-nums text-slate-500 whitespace-nowrap">
                          {formatDate(row.created_at)}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
