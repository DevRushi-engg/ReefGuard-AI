import { useState } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { formatNumber } from '../lib/noaa';
import type { ClimateRow } from '../types/api';

interface SingleMetricChartProps {
  title: string;
  unit: string;
  dataKey: 'sst_c' | 'anomaly_c' | 'dhw_c_weeks';
  rows: ClimateRow[];
  color: string;
  referenceLines?: Array<{ y: number; label: string; color: string }>;
  emptyMessage?: string;
  embedded?: boolean;
}

export function SingleMetricChart({
  title,
  unit,
  dataKey,
  rows,
  color,
  referenceLines = [],
  emptyMessage = 'No observations in selected window.',
  embedded = false,
}: SingleMetricChartProps) {
  const [showTable, setShowTable] = useState(false);

  const hasAnyNonNull = rows.some((r) => r[dataKey] !== null && r[dataKey] !== undefined);

  const containerClass = embedded
    ? 'space-y-3'
    : 'rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5';

  return (
    <div className={containerClass}>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-balance text-sm font-semibold text-[var(--rg-text,#172D3B)]">{title}</h3>
          <p className="text-xs text-[var(--rg-secondary,#526879)]">
            Unit: {unit} · Null observations rendered as gaps (not zero)
          </p>
        </div>
        {rows.length > 0 && (
          <button
            type="button"
            onClick={() => setShowTable((prev) => !prev)}
            className="inline-flex min-h-[32px] items-center rounded-md border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-bg,#F4F7FA)] px-2.5 py-1 text-xs font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-surface-muted,#EDF2F6)]"
            aria-expanded={showTable}
          >
            {showTable ? 'Hide data table' : 'View data table'}
          </button>
        )}
      </div>

      {rows.length === 0 || !hasAnyNonNull ? (
        <div className="flex h-52 items-center justify-center rounded-lg bg-[var(--rg-bg,#F4F7FA)] px-4 text-center text-sm text-[var(--rg-secondary,#526879)]">
          {emptyMessage}
        </div>
      ) : (
        <div className="h-56 w-full" role="img" aria-label={`${title} (${unit}) time series chart`}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
              <CartesianGrid stroke="#DCE5EB" strokeDasharray="3 3" />
              <XAxis
                dataKey="date"
                tick={{ fontSize: 12, fill: '#526879' }}
                minTickGap={24}
              />
              <YAxis
                tick={{ fontSize: 12, fill: '#526879' }}
                width={46}
                domain={['auto', 'auto']}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#FFFFFF',
                  borderColor: '#DCE5EB',
                  borderRadius: 8,
                  fontSize: 12,
                }}
                formatter={(value) => [
                  value === null || value === undefined
                    ? 'Missing (null)'
                    : `${formatNumber(Number(value), 2)} ${unit}`,
                  title,
                ]}
              />
              {referenceLines.map((ref) => (
                <ReferenceLine
                  key={ref.label}
                  y={ref.y}
                  stroke={ref.color}
                  strokeDasharray="4 4"
                  label={{
                    value: ref.label,
                    position: 'insideTopRight',
                    fill: ref.color,
                    fontSize: 12,
                  }}
                />
              ))}
              <Line
                type="monotone"
                dataKey={dataKey}
                stroke={color}
                strokeWidth={2}
                dot={false}
                connectNulls={false}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {showTable && rows.length > 0 && (
        <div className="mt-3 max-h-56 overflow-auto border-t border-[var(--rg-border,#DCE5EB)] pt-2">
          <table className="min-w-full divide-y divide-[var(--rg-border,#DCE5EB)] text-left text-xs tabular-nums">
            <thead className="sticky top-0 bg-[var(--rg-bg,#F4F7FA)] text-[var(--rg-secondary,#526879)]">
              <tr>
                <th scope="col" className="px-3 py-1.5 font-semibold">
                  Date (UTC)
                </th>
                <th scope="col" className="px-3 py-1.5 font-semibold">
                  {title} ({unit})
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--rg-border,#DCE5EB)]">
              {[...rows].reverse().map((row) => (
                <tr key={row.date}>
                  <td className="px-3 py-1.5 text-[var(--rg-text,#172D3B)]">{row.date}</td>
                  <td className="px-3 py-1.5 text-[var(--rg-text,#172D3B)]">
                    {row[dataKey] === null || row[dataKey] === undefined
                      ? 'null (missing)'
                      : formatNumber(row[dataKey], 3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
