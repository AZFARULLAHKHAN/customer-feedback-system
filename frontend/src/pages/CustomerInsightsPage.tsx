import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Layers } from 'lucide-react';
import { EmptyDataState } from '../components/EmptyDataState';
import type { InsightsResponse, NavSection } from '../types/feedback';

interface CustomerInsightsPageProps {
  data: InsightsResponse | null;
  loading: boolean;
  error: string | null;
  onNavigate: (section: NavSection) => void;
}

const PRIORITY_TEXT_CLASS: Record<'High' | 'Medium' | 'Low', string> = {
  High: 'text-red-700 font-semibold',
  Medium: 'text-amber-700 font-semibold',
  Low: 'text-slate-700 font-medium',
};

export function CustomerInsightsPage({
  data,
  loading,
  error,
  onNavigate,
}: CustomerInsightsPageProps) {
  if (loading && !data) {
    return (
      <div className="space-y-6">
        <div className="h-80 animate-pulse rounded-xl border border-slate-200 bg-white" />
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="h-64 animate-pulse rounded-xl border border-slate-200 bg-white" />
          <div className="h-64 animate-pulse rounded-xl border border-slate-200 bg-white" />
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-xl border border-red-200 bg-red-50/70 p-6 text-sm text-red-800">
        <p className="font-semibold text-red-900">Unable to load customer insights</p>
        <p className="mt-1">{error}</p>
      </div>
    );
  }

  const hasReviews = (data?.totals.total_reviews ?? 0) > 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-1">
        <h1 className="font-display text-2xl font-bold tracking-tight text-slate-900">
          Customer Insights & Aspect Analytics
        </h1>
        <p className="text-sm text-slate-600">
          Discover aspect-level sentiment trends, recurring complaints, and concrete improvement
          opportunities grounded in analyzed reviews.
        </p>
      </div>

      {!hasReviews ? (
        <EmptyDataState
          icon={<Layers className="h-5 w-5" />}
          title="No customer insights available yet"
          description="Aspect-wise sentiment analysis, complaint frequency rankings, and positive vs. negative feedback highlights are computed strictly from stored review classifications."
          actionLabel="Upload Bulk CSV"
          onAction={() => onNavigate('bulk')}
          secondaryActionLabel="Analyze Single Review"
          onSecondaryAction={() => onNavigate('analyze')}
        />
      ) : (
        <>
          {/* Aspect-Wise Sentiment Chart */}
          <section className="rounded-xl border border-slate-200 bg-white p-6">
            <h2 className="font-display text-base font-semibold text-slate-900">
              Aspect-Wise Sentiment Analysis
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Sentiment breakdown across key operational aspects (Product Quality, Delivery,
              Packaging, Price, Customer Service)
            </p>

            {data && data.aspect_breakdown.length > 0 ? (
              <div className="mt-5 h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={data.aspect_breakdown}
                    margin={{ top: 8, right: 16, left: -10, bottom: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis
                      dataKey="aspect"
                      tick={{ fontSize: 12, fill: '#334155' }}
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
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Bar dataKey="Positive" stackId="a" fill="#16A34A" radius={[0, 0, 0, 0]} />
                    <Bar dataKey="Neutral" stackId="a" fill="#D97706" radius={[0, 0, 0, 0]} />
                    <Bar dataKey="Negative" stackId="a" fill="#DC2626" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p className="mt-4 text-sm text-slate-500">
                No specific operational aspects have been tagged in the current reviews.
              </p>
            )}
          </section>

          {/* Improvement Opportunities + Frequently Mentioned Complaints */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <section className="rounded-xl border border-slate-200 bg-white lg:col-span-7">
              <div className="border-b border-slate-200 px-6 py-4">
                <h2 className="font-display text-base font-semibold text-slate-900">
                  Product & Service Improvement Opportunities
                </h2>
                <p className="mt-0.5 text-xs text-slate-500">
                  Operational areas ranked by observed negative mention count and negative share
                </p>
              </div>

              {data && data.improvement_opportunities.length > 0 ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                        <th className="px-6 py-3">Aspect</th>
                        <th className="px-4 py-3 text-right whitespace-nowrap">Negative</th>
                        <th className="px-4 py-3 text-right whitespace-nowrap">Total Mentions</th>
                        <th className="px-4 py-3 text-right whitespace-nowrap">Negative Share</th>
                        <th className="px-6 py-3 text-right whitespace-nowrap">Priority</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {data.improvement_opportunities.map((opp) => (
                        <tr key={opp.aspect} className="hover:bg-slate-50/70">
                          <td className="px-6 py-3.5 font-medium text-slate-900">{opp.aspect}</td>
                          <td className="px-4 py-3.5 text-right font-mono text-xs tabular-nums text-red-700">
                            {opp.negative_count.toLocaleString()}
                          </td>
                          <td className="px-4 py-3.5 text-right font-mono text-xs tabular-nums text-slate-700">
                            {opp.total_mentions.toLocaleString()}
                          </td>
                          <td className="px-4 py-3.5 text-right font-mono text-xs tabular-nums text-slate-900">
                            {opp.negative_rate.toFixed(1)}%
                          </td>
                          <td className="px-6 py-3.5 text-right text-xs">
                            <span className={PRIORITY_TEXT_CLASS[opp.priority]}>
                              {opp.priority}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="px-6 py-8 text-sm text-slate-500">
                  No negative aspect mentions detected yet.
                </p>
              )}
            </section>

            <section className="rounded-xl border border-slate-200 bg-white lg:col-span-5">
              <div className="border-b border-slate-200 px-6 py-4">
                <h2 className="font-display text-base font-semibold text-slate-900">
                  Frequently Mentioned Complaints
                </h2>
                <p className="mt-0.5 text-xs text-slate-500">
                  Most common issue themes across negative customer feedback
                </p>
              </div>

              {data && data.top_complaints.length > 0 ? (
                <ul className="divide-y divide-slate-200">
                  {data.top_complaints.map((item) => (
                    <li
                      key={item.complaint}
                      className="flex items-center justify-between gap-4 px-6 py-3.5 text-sm"
                    >
                      <span className="font-medium text-slate-800">{item.complaint}</span>
                      <span className="font-mono text-xs tabular-nums text-slate-600 whitespace-nowrap">
                        {item.count.toLocaleString()} ({item.share.toFixed(1)}%)
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="px-6 py-8 text-sm text-slate-500">
                  No complaints recorded yet.
                </p>
              )}
            </section>
          </div>

          {/* Common Positive vs Negative Feedback Samples */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <section className="rounded-xl border border-slate-200 bg-white">
              <div className="border-b border-slate-200 px-6 py-4">
                <h2 className="font-display text-base font-semibold text-slate-900">
                  Common Positive Feedback
                </h2>
                <p className="mt-0.5 text-xs text-slate-500">
                  Recent reviews classified as Positive by the ML model
                </p>
              </div>
              {data && data.common_positive_feedback.length > 0 ? (
                <ul className="divide-y divide-slate-200">
                  {data.common_positive_feedback.slice(0, 6).map((rev) => (
                    <li key={rev.id} className="px-6 py-4 space-y-1.5">
                      <p className="text-sm text-slate-800 leading-relaxed">{rev.review_text}</p>
                      <p className="text-xs text-slate-500">
                        <span className="font-medium text-emerald-700">Positive</span>
                        {rev.aspects.length > 0 && (
                          <>
                            {' · '}
                            <span>{rev.aspects.join(', ')}</span>
                          </>
                        )}
                      </p>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="px-6 py-8 text-sm text-slate-500">
                  No positive reviews stored yet.
                </p>
              )}
            </section>

            <section className="rounded-xl border border-slate-200 bg-white">
              <div className="border-b border-slate-200 px-6 py-4">
                <h2 className="font-display text-base font-semibold text-slate-900">
                  Common Negative Feedback
                </h2>
                <p className="mt-0.5 text-xs text-slate-500">
                  Recent reviews classified as Negative by the ML model
                </p>
              </div>
              {data && data.common_negative_feedback.length > 0 ? (
                <ul className="divide-y divide-slate-200">
                  {data.common_negative_feedback.slice(0, 6).map((rev) => (
                    <li key={rev.id} className="px-6 py-4 space-y-1.5">
                      <p className="text-sm text-slate-800 leading-relaxed">{rev.review_text}</p>
                      <p className="text-xs text-slate-500">
                        <span className="font-medium text-red-700">Negative</span>
                        {rev.complaints.length > 0 && (
                          <>
                            {' · '}
                            <span>{rev.complaints.join(', ')}</span>
                          </>
                        )}
                      </p>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="px-6 py-8 text-sm text-slate-500">
                  No negative reviews stored yet.
                </p>
              )}
            </section>
          </div>
        </>
      )}
    </div>
  );
}
