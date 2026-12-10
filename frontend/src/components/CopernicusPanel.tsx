import { useEffect, useRef, useState } from 'react';
import { Compass, Info, Loader2, Lock, RefreshCw, Waves } from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ApiError } from '../lib/api';
import { formatNumber, formatUtcTimestamp } from '../lib/noaa';
import {
  fetchRegionCopernicus,
  refreshRegionCopernicus,
  type CopernicusResult,
  type CopernicusRow,
} from '../lib/v03_copernicus';
import type { CapabilityInfo } from '../types/api';
import { ErrorAlert } from './ErrorAlert';
import { ProvenanceFootnote } from './ProvenanceFootnote';
import { ClimateStatusBadge } from './StatusBadge';

interface CopernicusMetricChartProps {
  title: string;
  unit: string;
  dataKey: 'currentSpeedMs' | 'thetaoC' | 'soPsu';
  rows: CopernicusRow[];
  color: string;
  decimals?: number;
  emptyMessage: string;
}

function CopernicusMetricChart({
  title,
  unit,
  dataKey,
  rows,
  color,
  decimals = 2,
  emptyMessage,
}: CopernicusMetricChartProps) {
  const [showTable, setShowTable] = useState(false);
  const hasAnyNonNull = rows.some((r) => r[dataKey] !== null && r[dataKey] !== undefined);

  return (
    <div className="rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-balance text-sm font-semibold text-[var(--rg-text,#172D3B)]">{title}</h3>
          <p className="text-xs text-[var(--rg-secondary,#526879)]">
            Unit: {unit} · Land-masked / missing days rendered as gaps (never zero-filled)
          </p>
        </div>
        {rows.length > 0 && (
          <button
            type="button"
            onClick={() => setShowTable((prev) => !prev)}
            className="inline-flex min-h-[32px] items-center rounded-md border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1 text-xs font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-surface-muted,#EDF2F6)]"
            aria-expanded={showTable}
          >
            {showTable ? 'Hide data table' : 'View data table'}
          </button>
        )}
      </div>

      {rows.length === 0 || !hasAnyNonNull ? (
        <div className="flex h-48 items-center justify-center rounded-lg bg-[var(--rg-panel,#FFFFFF)] px-4 text-center text-sm text-[var(--rg-secondary,#526879)]">
          {emptyMessage}
        </div>
      ) : (
        <div className="h-52 w-full" role="img" aria-label={`${title} (${unit}) time series chart`}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
              <CartesianGrid stroke="#DCE5EB" strokeDasharray="3 3" />
              <XAxis dataKey="date" tick={{ fontSize: 12, fill: '#526879' }} minTickGap={24} />
              <YAxis tick={{ fontSize: 12, fill: '#526879' }} width={50} domain={['auto', 'auto']} />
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
                    : `${formatNumber(Number(value), decimals)} ${unit}`,
                  title,
                ]}
              />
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
        <div className="mt-3 max-h-52 overflow-auto border-t border-[var(--rg-border,#DCE5EB)] pt-2">
          <table className="min-w-full divide-y divide-[var(--rg-border,#DCE5EB)] text-left text-xs tabular-nums">
            <thead className="sticky top-0 bg-[var(--rg-panel,#FFFFFF)] text-[var(--rg-secondary,#526879)]">
              <tr>
                <th scope="col" className="px-3 py-1.5 font-semibold">
                  Date (UTC)
                </th>
                <th scope="col" className="px-3 py-1.5 font-semibold">
                  {title} ({unit})
                </th>
                {dataKey === 'currentSpeedMs' && (
                  <>
                    <th scope="col" className="px-3 py-1.5 font-semibold">
                      uo / vo (m/s)
                    </th>
                    <th scope="col" className="px-3 py-1.5 font-semibold">
                      Dir (°)
                    </th>
                  </>
                )}
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--rg-border,#DCE5EB)]">
              {[...rows].reverse().map((row) => (
                <tr key={row.date}>
                  <td className="px-3 py-1.5 text-[var(--rg-text,#172D3B)]">{row.date}</td>
                  <td className="px-3 py-1.5 text-[var(--rg-text,#172D3B)]">
                    {row[dataKey] === null || row[dataKey] === undefined
                      ? 'null (missing)'
                      : formatNumber(row[dataKey], decimals)}
                  </td>
                  {dataKey === 'currentSpeedMs' && (
                    <>
                      <td className="px-3 py-1.5 text-[var(--rg-secondary,#526879)]">
                        {row.uoMs !== null && row.uoMs !== undefined
                          ? formatNumber(row.uoMs, 3)
                          : '—'}{' '}
                        /{' '}
                        {row.voMs !== null && row.voMs !== undefined
                          ? formatNumber(row.voMs, 3)
                          : '—'}
                      </td>
                      <td className="px-3 py-1.5 text-[var(--rg-secondary,#526879)]">
                        {row.currentDirDeg !== null && row.currentDirDeg !== undefined
                          ? `${formatNumber(row.currentDirDeg, 1)}°`
                          : '—'}
                      </td>
                    </>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

interface CopernicusPanelProps {
  regionId: string;
  days: number;
  asOf: string;
  capability?: CapabilityInfo;
  onRefreshComplete?: () => void;
}

export function CopernicusPanel({
  regionId,
  days,
  asOf,
  capability,
  onRefreshComplete,
}: CopernicusPanelProps) {
  const boundedDays = Math.min(Math.max(days, 1), 90);
  const canQueryApi = Boolean(
    capability &&
      capability.enabled &&
      capability.status !== 'blocked' &&
      capability.status !== 'disabled' &&
      capability.errorCode !== 'COPERNICUS_TOOLBOX_MISSING',
  );

  const [data, setData] = useState<CopernicusResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [reloadTick, setReloadTick] = useState(0);
  const refreshAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      refreshAbortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (!regionId || !canQueryApi) {
      setData(null);
      setError(null);
      return;
    }
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    fetchRegionCopernicus(regionId, {
      days: boundedDays,
      asOf: asOf || null,
      signal: controller.signal,
    })
      .then((res) => setData(res))
      .catch((err) => {
        if ((err as Error).name === 'AbortError') return;
        setError(err instanceof Error ? err : new Error('Failed to load Copernicus cache.'));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [regionId, boundedDays, asOf, canQueryApi, reloadTick]);

  if (!capability) {
    return null;
  }

  if (!canQueryApi) {
    return (
      <section
        aria-label="Copernicus Marine Physical Analysis"
        className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Lock className="h-4 w-4 text-[var(--rg-attention,#A65B13)]" aria-hidden="true" />
            <h2 className="text-balance text-base font-semibold text-[var(--rg-text,#172D3B)]">
              Copernicus Marine Ocean Currents, Temperature &amp; Salinity
            </h2>
          </div>
          <span className="rounded-full bg-[var(--rg-attention-bg,#FDF6EC)] px-2.5 py-0.5 text-xs font-semibold text-[var(--rg-attention,#A65B13)]">
            {capability.status} ({capability.errorCode ?? 'UNAVAILABLE'})
          </span>
        </div>
        <p className="mt-2 max-w-[72ch] text-xs leading-relaxed text-[var(--rg-secondary,#526879)]">
          {capability.disclaimer}
        </p>
        <p className="mt-2 max-w-[72ch] font-mono text-xs text-[var(--rg-secondary,#526879)]">
          Product: GLOBAL_ANALYSISFORECAST_PHY_001_024 · Datasets: uo/vo, thetao, so · Configure{' '}
          <code>ENABLE_COPERNICUS=true</code> and{' '}
          <code>COPERNICUSMARINE_SERVICE_USERNAME</code> / <code>PASSWORD</code> to enable.
        </p>
      </section>
    );
  }

  const handleRefresh = async () => {
    if (!regionId || refreshing) return;
    refreshAbortRef.current?.abort();
    const controller = new AbortController();
    refreshAbortRef.current = controller;

    setRefreshing(true);
    setError(null);
    try {
      const res = await refreshRegionCopernicus(regionId, {
        days: boundedDays,
        signal: controller.signal,
      });
      setData(res);
      onRefreshComplete?.();
    } catch (err) {
      if ((err as Error).name === 'AbortError') return;
      setError(err instanceof Error ? err : new Error('Copernicus Marine refresh failed.'));
    } finally {
      if (!controller.signal.aborted) setRefreshing(false);
    }
  };

  return (
    <section
      aria-label="Copernicus Marine Physical Analysis"
      className="space-y-4 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <Waves className="h-4 w-4 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
            <h2 className="text-balance text-base font-semibold text-[var(--rg-text,#172D3B)]">
              Copernicus Marine Ocean Currents, Temperature &amp; Salinity
            </h2>
            {data && <ClimateStatusBadge status={data.status} />}
            <span className="rounded-full bg-[var(--rg-surface-muted,#EDF2F6)] px-2.5 py-0.5 font-mono text-xs text-[var(--rg-secondary,#526879)]">
              {boundedDays}d window · 1/12° (~9 km)
            </span>
          </div>
          <p className="mt-1 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
            Independent surface slice (
            <strong className="text-[var(--rg-text,#172D3B)]">
              {data?.depthM !== null && data?.depthM !== undefined
                ? `${data.depthM.toFixed(2)} m`
                : '~0.49 m'}
            </strong>
            ) from <code>GLOBAL_ANALYSISFORECAST_PHY_001_024</code>. Separate from NOAA CRW 5 km
            virtual station thermal stress series.
          </p>
          {data && (
            <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
              <span>
                Latest observation:{' '}
                <strong className="text-[var(--rg-text,#172D3B)]">{data.observationDate ?? '—'}</strong>
              </span>
              <span>
                Cache retrieved:{' '}
                <strong className="text-[var(--rg-text,#172D3B)]">
                  {formatUtcTimestamp(data.fetchedAt)}
                </strong>
              </span>
              {data.bbox && (
                <span>
                  BBox:{' '}
                  <strong className="font-mono text-[var(--rg-text,#172D3B)]">
                    [{data.bbox.minLat.toFixed(2)}..{data.bbox.maxLat.toFixed(2)},{' '}
                    {data.bbox.minLon.toFixed(2)}..{data.bbox.maxLon.toFixed(2)}]
                  </strong>
                </span>
              )}
            </div>
          )}
        </div>

        <button
          type="button"
          disabled={!regionId || refreshing}
          onClick={() => void handleRefresh()}
          className="inline-flex min-h-[32px] items-center gap-1.5 rounded-md border border-[var(--rg-primary-ink,#066D70)] bg-[var(--rg-panel,#FFFFFF)] px-3 py-1.5 text-xs font-medium text-[var(--rg-primary-ink,#066D70)] hover:bg-[var(--rg-surface-muted,#EDF2F6)] disabled:cursor-not-allowed disabled:opacity-50"
        >
          {refreshing ? (
            <>
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              Fetching Copernicus…
            </>
          ) : (
            <>
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              Refresh Copernicus
            </>
          )}
        </button>
      </div>

      {error && (
        <ErrorAlert
          title="Copernicus Marine request failed"
          error={error}
          onRetry={() => setReloadTick((t) => t + 1)}
        />
      )}

      {data && data.warnings.length > 0 && (
        <ul className="space-y-1 rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3 text-xs text-[var(--rg-secondary,#526879)]">
          {data.warnings.map((w, i) => (
            <li key={i} className="flex items-start gap-1.5">
              <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--rg-unknown,#64748B)]" aria-hidden="true" />
              <span>{w}</span>
            </li>
          ))}
        </ul>
      )}

      {loading && !data ? (
        <div className="h-44 animate-pulse rounded-lg bg-[var(--rg-bg,#F4F7FA)]" />
      ) : (
        <>
          {data && (
            <div className="grid gap-3 sm:grid-cols-3">
              <div className="rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3">
                <div className="flex items-center gap-1.5 text-xs text-[var(--rg-secondary,#526879)]">
                  <Compass className="h-3.5 w-3.5 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
                  Surface Current Speed
                </div>
                <div className="mt-1 text-xl font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                  {data.latest?.currentSpeedMs !== null && data.latest?.currentSpeedMs !== undefined
                    ? `${formatNumber(data.latest.currentSpeedMs, 3)} m/s`
                    : '—'}
                </div>
                <div className="mt-0.5 text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
                  Dir:{' '}
                  {data.latest?.currentDirDeg !== null && data.latest?.currentDirDeg !== undefined
                    ? `${formatNumber(data.latest.currentDirDeg, 1)}° (toward)`
                    : '—'}{' '}
                  · uo{' '}
                  {data.latest?.uoMs !== null && data.latest?.uoMs !== undefined
                    ? formatNumber(data.latest.uoMs, 3)
                    : '—'}
                  , vo{' '}
                  {data.latest?.voMs !== null && data.latest?.voMs !== undefined
                    ? formatNumber(data.latest.voMs, 3)
                    : '—'}
                </div>
              </div>

              <div className="rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3">
                <div className="text-xs text-[var(--rg-secondary,#526879)]">Sea Water Potential Temp (thetao)</div>
                <div className="mt-1 text-xl font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                  {data.latest?.thetaoC !== null && data.latest?.thetaoC !== undefined
                    ? `${formatNumber(data.latest.thetaoC, 2)} °C`
                    : '—'}
                </div>
                <div className="mt-0.5 text-xs text-[var(--rg-secondary,#526879)]">
                  Surface model layer (~0.49 m)
                </div>
              </div>

              <div className="rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3">
                <div className="text-xs text-[var(--rg-secondary,#526879)]">Sea Water Salinity (so)</div>
                <div className="mt-1 text-xl font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                  {data.latest?.soPsu !== null && data.latest?.soPsu !== undefined
                    ? `${formatNumber(data.latest.soPsu, 2)} PSU`
                    : '—'}
                </div>
                <div className="mt-0.5 text-xs text-[var(--rg-secondary,#526879)]">
                  Practical salinity (1e-3)
                </div>
              </div>
            </div>
          )}

          <div className="grid gap-4 lg:grid-cols-3">
            <CopernicusMetricChart
              title="Ocean Current Speed (hypot(uo, vo))"
              unit="m/s"
              dataKey="currentSpeedMs"
              rows={data?.rows ?? []}
              color="#087F83"
              decimals={3}
              emptyMessage="No cached Copernicus current rows. Click 'Refresh Copernicus' when online."
            />

            <CopernicusMetricChart
              title="Sea Water Temperature (thetao)"
              unit="°C"
              dataKey="thetaoC"
              rows={data?.rows ?? []}
              color="#102D43"
              decimals={2}
              emptyMessage="No cached Copernicus temperature rows."
            />

            <CopernicusMetricChart
              title="Sea Water Salinity (so)"
              unit="PSU"
              dataKey="soPsu"
              rows={data?.rows ?? []}
              color="#0E7490"
              decimals={2}
              emptyMessage="No cached Copernicus salinity rows."
            />
          </div>

          <ProvenanceFootnote
            sourceLabel={`Copernicus Marine ${data?.productId ?? 'GLOBAL_ANALYSISFORECAST_PHY_001_024'} (${data?.parserVersion ?? 'copernicus-cmems-v1'})`}
            sourceUrl="https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_PHY_001_024/description"
            detail={
              data?.rawSha256
                ? `${data.license} · ${data.resolution} · Bundle SHA-256: ${data.rawSha256}`
                : `${capability.license ?? 'Copernicus Marine Service License'} · ${data?.resolution ?? '1/12° (~9 km)'}`
            }
          />
        </>
      )}
    </section>
  );
}
