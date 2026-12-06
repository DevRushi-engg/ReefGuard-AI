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
}

export function SingleMetricChart({
  title,
  unit,
  dataKey,
  rows,
  color,
  referenceLines = [],
  emptyMessage = 'No observations in selected window.',
}: SingleMetricChartProps) {
  const [showTable, setShowTable] = useState(false);

  const hasAnyNonNull = rows.some((r) => r[dataKey] !== null && r[dataKey] !== undefined);

  return (
    <div className="rounded-xl border border-[#DCE5EB] bg-white p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-[#172D3B]">{title}</h3>
          <p className="text-xs text-[#526879]">
            Unit: {unit} · Null observations rendered as gaps (not zero)
          </p>
        </div>
        {rows.length > 0 && (
          <button
            type="button"
            onClick={() => setShowTable((prev) => !prev)}
            className="rounded-md border border-[#DCE5EB] bg-[#F4F7FA] px-2.5 py-1 text-xs font-medium text-[#172D3B] hover:bg-slate-200/70"
            aria-expanded={showTable}
          >
            {showTable ? 'Hide data table' : 'View data table'}
          </button>
        )}
      </div>

      {rows.length === 0 || !hasAnyNonNull ? (
        <div className="flex h-52 items-center justify-center rounded-lg border border-dashed border-[#DCE5EB] bg-[#F4F7FA] px-4 text-center text-sm text-[#526879]">
          {emptyMessage}
        </div>
      ) : (
        <div className="h-56 w-full" role="img" aria-label={`${title} (${unit}) time series chart`}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
              <CartesianGrid stroke="#DCE5EB" strokeDasharray="3 3" />
              <XAxis
                dataKey="date"
                tick={{ fontSize: 11, fill: '#526879' }}
                minTickGap={24}
              />
              <YAxis
                tick={{ fontSize: 11, fill: '#526879' }}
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
                    fontSize: 10,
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
        <div className="mt-3 max-h-56 overflow-auto rounded-lg border border-[#DCE5EB]">
          <table className="min-w-full divide-y divide-[#DCE5EB] text-left text-xs tabular-nums">
            <thead className="sticky top-0 bg-[#F4F7FA] text-[#526879]">
              <tr>
                <th scope="col" className="px-3 py-1.5 font-semibold">
                  Date (UTC)
                </th>
                <th scope="col" className="px-3 py-1.5 font-semibold">
                  {title} ({unit})
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#DCE5EB]">
              {[...rows].reverse().map((row) => (
                <tr key={row.date}>
                  <td className="px-3 py-1.5 text-[#172D3B]">{row.date}</td>
                  <td className="px-3 py-1.5 text-[#172D3B]">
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
