import { useEffect, useRef, useState } from 'react';
import { ExternalLink, Info, Loader2, RefreshCw } from 'lucide-react';
import { SingleMetricChart } from '../components/ClimateCharts';
import { CopernicusPanel } from '../components/CopernicusPanel';
import { ErrorAlert } from '../components/ErrorAlert';
import { ProvenanceFootnote } from '../components/ProvenanceFootnote';
import { SstForecastPanel } from '../components/SstForecastPanel';
import { AlertCodeBadge, ClimateStatusBadge } from '../components/StatusBadge';
import { useAppContext } from '../context/AppContext';
import {
  ApiError,
  fetchRegionClimate,
  getOutlook,
  refreshOutlook,
  refreshRegionClimate,
} from '../lib/api';
import { fetchRegionSstForecast, type SstForecastResponse } from '../lib/v03_forecast';
import {
  formatNumber,
  formatUtcTimestamp,
  NOAA_ALERT_LEVELS,
  todayUtcIso,
} from '../lib/noaa';
import type { ClimateResult, OutlookResponse } from '../types/api';

export function ClimatePage() {
  const {
    capabilities,
    regions,
    regionsError,
    selectedRegionId,
    setSelectedRegionId,
    reloadSystemState,
  } = useAppContext();

  const [days, setDays] = useState<30 | 90 | 365>(90);
  const [asOf, setAsOf] = useState<string>('');
  const [climate, setClimate] = useState<ClimateResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [reloadTick, setReloadTick] = useState(0);

  const [forecast, setForecast] = useState<SstForecastResponse | null>(null);
  const [forecastLoading, setForecastLoading] = useState(false);
  const [forecastError, setForecastError] = useState<string | null>(null);
  const sstForecastEnabled =
    capabilities.sst_forecast?.status === 'ready' && capabilities.sst_forecast?.liveIntegrated;

  const [outlook, setOutlook] = useState<OutlookResponse | null>(null);
  const [outlookLoading, setOutlookLoading] = useState(true);
  const [outlookRefreshing, setOutlookRefreshing] = useState(false);
  const [outlookError, setOutlookError] = useState<ApiError | Error | null>(null);

  const refreshAbortRef = useRef<AbortController | null>(null);
  const outlookRefreshAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      refreshAbortRef.current?.abort();
      outlookRefreshAbortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setOutlookLoading(true);
    setOutlookError(null);

    getOutlook(controller.signal)
      .then((res) => setOutlook(res))
      .catch((err) => {
        if ((err as Error).name === 'AbortError') return;
        setOutlookError(err instanceof Error ? err : new Error('Failed to load outlook metadata.'));
      })
      .finally(() => {
        if (!controller.signal.aborted) setOutlookLoading(false);
      });

    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!selectedRegionId) return;
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    fetchRegionClimate(selectedRegionId, {
      days,
      asOf: asOf || null,
      signal: controller.signal,
    })
      .then((res) => {
        setClimate(res);
      })
      .catch((err) => {
        if ((err as Error).name === 'AbortError') return;
        setError(err instanceof Error ? err : new Error('Failed to load cached climate data.'));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [selectedRegionId, days, asOf, reloadTick]);

  useEffect(() => {
    if (!selectedRegionId || !sstForecastEnabled) {
      setForecast(null);
      setForecastError(null);
      return;
    }
    const controller = new AbortController();
    setForecastLoading(true);
    setForecastError(null);

    fetchRegionSstForecast(selectedRegionId, {
      asOf: asOf || null,
      signal: controller.signal,
    })
      .then((res) => setForecast(res))
      .catch((err) => {
        if ((err as Error).name === 'AbortError') return;
        setForecastError(err instanceof Error ? err.message : 'SST forecast request failed.');
      })
      .finally(() => {
        if (!controller.signal.aborted) setForecastLoading(false);
      });

    return () => controller.abort();
  }, [selectedRegionId, asOf, reloadTick, sstForecastEnabled, climate?.fetchedAt]);

  const handleRefreshFromNoaa = async () => {
    if (!selectedRegionId || refreshing) return;
    refreshAbortRef.current?.abort();
    const controller = new AbortController();
    refreshAbortRef.current = controller;

    setRefreshing(true);
    setError(null);
    try {
      const res = await refreshRegionClimate(selectedRegionId, {
        days,
        signal: controller.signal,
      });
      setAsOf('');
      setClimate(res);
    } catch (err) {
      if ((err as Error).name === 'AbortError') return;
      setError(err instanceof Error ? err : new Error('NOAA refresh failed.'));
    } finally {
      if (!controller.signal.aborted) setRefreshing(false);
    }
  };

  const handleRefreshOutlook = async () => {
    if (outlookRefreshing) return;
    outlookRefreshAbortRef.current?.abort();
    const controller = new AbortController();
    outlookRefreshAbortRef.current = controller;

    setOutlookRefreshing(true);
    setOutlookError(null);
    try {
      const res = await refreshOutlook(controller.signal);
      setOutlook(res);
    } catch (err) {
      if ((err as Error).name === 'AbortError') return;
      setOutlookError(err instanceof Error ? err : new Error('NOAA outlook refresh failed.'));
    } finally {
      if (!controller.signal.aborted) setOutlookRefreshing(false);
    }
  };

  const todayIso = todayUtcIso();

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-balance text-2xl font-semibold text-[var(--rg-text,#172D3B)]">
            NOAA Climate Monitor
          </h1>
          <p className="mt-1 max-w-[72ch] text-sm text-[var(--rg-secondary,#526879)]">
            Regional 5 km satellite thermal stress indicators from NOAA Coral Reef Watch virtual
            stations. Cache reads never trigger hidden network fetches.
          </p>
        </div>

        <button
          type="button"
          disabled={!selectedRegionId || refreshing}
          onClick={() => void handleRefreshFromNoaa()}
          className="inline-flex min-h-[36px] items-center gap-2 rounded-md bg-[var(--rg-primary-ink,#066D70)] px-4 py-2 text-sm font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)] disabled:cursor-not-allowed disabled:opacity-50"
        >
          {refreshing ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              Fetching NOAA…
            </>
          ) : (
            <>
              <RefreshCw className="h-4 w-4" aria-hidden="true" />
              Refresh from NOAA
            </>
          )}
        </button>
      </div>

      {/* Controls Bar */}
      <div className="flex flex-wrap items-end gap-4 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4">
        <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
          Station Region
          <select
            value={selectedRegionId}
            onChange={(e) => setSelectedRegionId(e.target.value)}
            disabled={regions.length === 0}
            className="mt-1 block min-h-[36px] rounded-md border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] px-3 py-1.5 text-sm text-[var(--rg-text,#172D3B)]"
          >
            {regions.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name}
              </option>
            ))}
          </select>
        </label>

        <div>
          <span className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
            Time Window
          </span>
          <div className="mt-1 inline-flex rounded-md border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-bg,#F4F7FA)] p-0.5">
            {([30, 90, 365] as const).map((d) => (
              <button
                key={d}
                type="button"
                onClick={() => setDays(d)}
                aria-pressed={days === d}
                className={`min-h-[30px] rounded px-3 py-1 text-xs font-medium tabular-nums ${
                  days === d
                    ? 'bg-[var(--rg-primary-ink,#066D70)] text-white'
                    : 'text-[var(--rg-secondary,#526879)] hover:text-[var(--rg-text,#172D3B)]'
                }`}
              >
                {d} days
              </button>
            ))}
          </div>
        </div>

        <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
          As-of Date (optional, ≤ {todayIso})
          <div className="mt-1 flex items-center gap-2">
            <input
              type="date"
              max={todayIso}
              value={asOf}
              onChange={(e) => setAsOf(e.target.value)}
              className="min-h-[36px] rounded-md border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-sm text-[var(--rg-text,#172D3B)] tabular-nums"
            />
            {asOf && (
              <button
                type="button"
                onClick={() => setAsOf('')}
                className="min-h-[36px] rounded-md border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-bg,#F4F7FA)] px-2.5 py-1.5 text-xs text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-surface-muted,#EDF2F6)]"
              >
                Clear
              </button>
            )}
          </div>
        </label>
      </div>

      {regionsError && (
        <ErrorAlert
          title="Failed to load regions"
          error={regionsError}
          onRetry={reloadSystemState}
        />
      )}

      {error && (
        <ErrorAlert
          title="Climate request failed"
          error={error}
          onRetry={() => setReloadTick((t) => t + 1)}
        />
      )}

      {/* Latest Snapshot Summary */}
      {climate && (
        <section className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-balance text-lg font-semibold text-[var(--rg-text,#172D3B)]">
                  {climate.stationName}
                </h2>
                <ClimateStatusBadge status={climate.status} delayed={climate.delayed} />
                <AlertCodeBadge
                  code={climate.latest?.alert_code}
                  label={climate.latestAlertLabel}
                />
              </div>
              <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
                <span>
                  Latest observation date:{' '}
                  <strong className="text-[var(--rg-text,#172D3B)]">{climate.observationDate ?? '—'}</strong>
                </span>
                <span>
                  Cache retrieved:{' '}
                  <strong className="text-[var(--rg-text,#172D3B)]">
                    {formatUtcTimestamp(climate.fetchedAt)}
                  </strong>
                </span>
                {climate.marker && (
                  <span>
                    Station center:{' '}
                    <strong className="font-mono text-[var(--rg-text,#172D3B)]">
                      {climate.marker.lat.toFixed(3)}, {climate.marker.lon.toFixed(3)}
                    </strong>
                  </span>
                )}
              </div>
            </div>
          </div>

          {climate.warnings.length > 0 && (
            <ul className="mt-3 space-y-1 rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3 text-xs text-[var(--rg-secondary,#526879)]">
              {climate.warnings.map((w, i) => (
                <li key={i} className="flex items-start gap-1.5">
                  <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--rg-unknown,#64748B)]" aria-hidden="true" />
                  <span>{w}</span>
                </li>
              ))}
            </ul>
          )}

          <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3">
              <div className="text-xs text-[var(--rg-secondary,#526879)]">SST (90th HS)</div>
              <div className="mt-1 text-xl font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                {climate.latest ? `${formatNumber(climate.latest.sst_c, 2)} °C` : '—'}
              </div>
              <div className="mt-0.5 text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
                Min {formatNumber(climate.latest?.sst_min_c, 2)} · Max{' '}
                {formatNumber(climate.latest?.sst_max_c, 2)} °C
              </div>
            </div>
            <div className="rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3">
              <div className="text-xs text-[var(--rg-secondary,#526879)]">SST Anomaly (SSTA)</div>
              <div className="mt-1 text-xl font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                {climate.latest?.anomaly_c !== null && climate.latest?.anomaly_c !== undefined
                  ? `${climate.latest.anomaly_c >= 0 ? '+' : ''}${formatNumber(
                      climate.latest.anomaly_c,
                      3,
                    )} °C`
                  : '—'}
              </div>
              <div className="mt-0.5 text-xs text-[var(--rg-secondary,#526879)]">Departure from climatology</div>
            </div>
            <div className="rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3">
              <div className="text-xs text-[var(--rg-secondary,#526879)]">Coral Bleaching HotSpot</div>
              <div className="mt-1 text-xl font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                {climate.latest ? `${formatNumber(climate.latest.hotspot_c, 2)} °C` : '—'}
              </div>
              <div className="mt-0.5 text-xs text-[var(--rg-secondary,#526879)]">Above MMM threshold</div>
            </div>
            <div className="rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3">
              <div className="text-xs text-[var(--rg-secondary,#526879)]">Degree Heating Weeks (DHW)</div>
              <div className="mt-1 text-xl font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                {climate.latest ? `${formatNumber(climate.latest.dhw_c_weeks, 2)} °C-weeks` : '—'}
              </div>
              <div className="mt-0.5 text-xs text-[var(--rg-secondary,#526879)]">12-week cumulative stress</div>
            </div>
          </div>

          <ProvenanceFootnote
            sourceLabel={`NOAA CRW Virtual Station (${climate.parserVersion})`}
            sourceUrl={climate.sourceUrl}
            detail={
              climate.rawSha256
                ? `Raw snapshot SHA-256: ${climate.rawSha256}`
                : 'No cached raw snapshot'
            }
          />
        </section>
      )}

      {/* Plain-English Metric Guide (B5) */}
      <details className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 text-xs">
        <summary className="cursor-pointer font-semibold text-[var(--rg-text,#172D3B)]">
          How to read these NOAA metrics (SST, SSTA, HotSpot, DHW)
        </summary>
        <dl className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3">
            <dt className="font-semibold text-[var(--rg-text,#172D3B)]">SST (Sea Surface Temperature)</dt>
            <dd className="mt-1 text-[var(--rg-secondary,#526879)]">
              Satellite-derived surface water temperature (°C) across the 5 km regional polygon.
            </dd>
          </div>
          <div className="rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3">
            <dt className="font-semibold text-[var(--rg-text,#172D3B)]">SST Anomaly (SSTA)</dt>
            <dd className="mt-1 text-[var(--rg-secondary,#526879)]">
              Departure (°C) from the long-term climatological mean for that day of the year.
            </dd>
          </div>
          <div className="rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3">
            <dt className="font-semibold text-[var(--rg-text,#172D3B)]">Coral Bleaching HotSpot (HS)</dt>
            <dd className="mt-1 text-[var(--rg-secondary,#526879)]">
              Positive temperature excess (°C) above the Maximum Monthly Mean (MMM) climatology.
            </dd>
          </div>
          <div className="rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3">
            <dt className="font-semibold text-[var(--rg-text,#172D3B)]">Degree Heating Weeks (DHW)</dt>
            <dd className="mt-1 text-[var(--rg-secondary,#526879)]">
              12-week rolling accumulation of HotSpots ≥ 1.0 °C; ≥ 4 °C-w signals Bleaching Alert Level 1.
            </dd>
          </div>
        </dl>
      </details>

      {/* Three Separate Metric Charts */}
      {loading && !climate ? (
        <div className="space-y-4">
          <div className="h-64 animate-pulse rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)]" />
          <div className="h-64 animate-pulse rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)]" />
        </div>
      ) : (
        <div className="space-y-6">
          <SingleMetricChart
            title="Sea Surface Temperature (SST @ 90th HS)"
            unit="°C"
            dataKey="sst_c"
            rows={climate?.rows ?? []}
            color="#087F83"
            emptyMessage="No cached SST rows available. Click 'Refresh from NOAA' when online."
          />

          <SingleMetricChart
            title="Sea Surface Temperature Anomaly (SSTA @ 90th HS)"
            unit="°C"
            dataKey="anomaly_c"
            rows={climate?.rows ?? []}
            color="#102D43"
            referenceLines={[{ y: 0, label: '0 °C baseline', color: '#64748B' }]}
            emptyMessage="No cached SST anomaly rows available."
          />

          <SingleMetricChart
            title="Degree Heating Weeks (DHW)"
            unit="°C-weeks"
            dataKey="dhw_c_weeks"
            rows={climate?.rows ?? []}
            color="#A65B13"
            referenceLines={[
              { y: 4, label: 'Alert Level 1 (4 °C-w)', color: '#A65B13' },
              { y: 8, label: 'Alert Level 2 (8 °C-w)', color: '#AD3737' },
            ]}
            emptyMessage="No cached DHW rows available."
          />
        </div>
      )}

      {/* Copernicus Marine Physical Analysis (Independent from NOAA) */}
      {selectedRegionId && (
        <CopernicusPanel
          regionId={selectedRegionId}
          days={days}
          asOf={asOf}
          capability={capabilities.copernicus_marine}
          onRefreshComplete={reloadSystemState}
        />
      )}

      {/* Experimental PyTorch LSTM Regional SST Trajectory (Gated, Clearly Separate from NOAA Outlook) */}
      {sstForecastEnabled && (
        <SstForecastPanel
          enabled={sstForecastEnabled}
          forecast={forecast}
          loading={forecastLoading}
          errorMessage={forecastError}
        />
      )}

      {/* Verified 0..7 Alert Scale Legend + Official External NOAA 4-Month Outlook (S13) */}
      <div className="grid gap-6 lg:grid-cols-12">
        <section className="min-w-0 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5 lg:col-span-7">
          <h2 className="text-balance text-base font-semibold text-[var(--rg-text,#172D3B)]">
            NOAA CRW v3.1 Bleaching Alert Area (BAA_7day_max) Scale (0–7)
          </h2>
          <p className="mt-1 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
            Verified against NOAA CRW 5 km v3.1 (Dec 2023 expanded Alert Levels 3–5).
          </p>
          <div className="mt-3 grid gap-2 sm:grid-cols-2">
            {NOAA_ALERT_LEVELS.map((lvl) => (
              <div
                key={lvl.code}
                className="flex items-center justify-between rounded-lg bg-[var(--rg-bg,#F4F7FA)] px-3 py-2 text-xs tabular-nums"
              >
                <span className="flex items-center gap-2 font-medium text-[var(--rg-text,#172D3B)]">
                  <span
                    className="h-2.5 w-2.5 shrink-0 rounded-full"
                    style={{ backgroundColor: lvl.color }}
                    aria-hidden="true"
                  />
                  <span>
                    {lvl.code}: {lvl.label}
                  </span>
                </span>
                <span className="font-mono text-[var(--rg-secondary,#526879)]">{lvl.criteria}</span>
              </div>
            ))}
          </div>
        </section>

        <section className="min-w-0 flex flex-col justify-between space-y-4 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5 lg:col-span-5">
          <div className="space-y-3">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <h2 className="text-balance text-base font-semibold text-[var(--rg-text,#172D3B)]">
                  Official External NOAA 4-Month Outlook (CFSv2 v5)
                </h2>
                <p className="mt-0.5 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
                  External NOAA CFSv2 v5 experimental outlook; not a local ReefGuard LSTM forecast.
                </p>
              </div>
              <button
                type="button"
                disabled={outlookRefreshing}
                onClick={() => void handleRefreshOutlook()}
                className="inline-flex min-h-[32px] items-center gap-1.5 rounded-md border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-bg,#F4F7FA)] px-2.5 py-1.5 text-xs font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-surface-muted,#EDF2F6)] disabled:opacity-60"
              >
                {outlookRefreshing ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                    Refreshing…
                  </>
                ) : (
                  <>
                    <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                    Refresh outlook
                  </>
                )}
              </button>
            </div>

            {outlookError && (
              <ErrorAlert
                title="Outlook metadata check failed"
                error={outlookError}
                onRetry={() => void handleRefreshOutlook()}
              />
            )}

            {outlookLoading && !outlook ? (
              <div className="h-24 animate-pulse rounded-lg bg-[var(--rg-bg,#F4F7FA)]" />
            ) : outlook ? (
              <div className="space-y-2.5">
                <div className="flex flex-wrap items-center gap-2">
                  <ClimateStatusBadge
                    status={outlook.status === 'live' ? 'live' : outlook.status === 'cached' ? 'cached' : 'unavailable'}
                  />
                  <span className="rounded-full bg-[var(--rg-surface-muted,#EDF2F6)] px-2.5 py-0.5 font-mono text-xs text-[var(--rg-secondary,#526879)]">
                    Resolution: {outlook.resolution}
                  </span>
                </div>

                <dl className="grid grid-cols-1 gap-1.5 rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3 text-xs tabular-nums sm:grid-cols-2">
                  <div>
                    <dt className="text-[var(--rg-secondary,#526879)]">Issued At</dt>
                    <dd className="font-medium text-[var(--rg-text,#172D3B)]">
                      {outlook.issuedAt ? formatUtcTimestamp(outlook.issuedAt) : 'Unavailable'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--rg-secondary,#526879)]">Valid Period</dt>
                    <dd className="font-medium text-[var(--rg-text,#172D3B)]">
                      {outlook.validPeriod ?? 'See official NOAA product page'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--rg-secondary,#526879)]">Fetched At</dt>
                    <dd className="text-[var(--rg-text,#172D3B)]">{formatUtcTimestamp(outlook.fetchedAt)}</dd>
                  </div>
                  <div>
                    <dt className="text-[var(--rg-secondary,#526879)]">Raw SHA-256</dt>
                    <dd className="truncate font-mono text-[var(--rg-text,#172D3B)]" title={outlook.rawSha256 ?? ''}>
                      {outlook.rawSha256 ? `${outlook.rawSha256.slice(0, 16)}…` : '—'}
                    </dd>
                  </div>
                </dl>

                {outlook.sourceUrl && (
                  <figure className="overflow-hidden rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-2">
                    <img
                      src={outlook.sourceUrl}
                      alt="Official NOAA CRW 4-Month Coral Bleaching Outlook (CFSv2 v5, 90% probability)"
                      referrerPolicy="no-referrer"
                      onError={(e) => {
                        e.currentTarget.style.display = 'none';
                        const fallback = e.currentTarget.nextElementSibling as HTMLElement | null;
                        if (fallback) fallback.style.display = 'block';
                      }}
                      className="max-h-48 w-full rounded bg-[var(--rg-panel,#FFFFFF)] object-contain"
                    />
                    <div
                      style={{ display: 'none' }}
                      className="rounded bg-[var(--rg-attention-bg,#FDF6EC)] px-3 py-2 text-xs text-[var(--rg-attention,#A65B13)]"
                    >
                      External NOAA 4-Month Outlook map image could not be loaded (offline or blocked).
                      Cached metadata and official NOAA link remain available.
                    </div>
                    <figcaption className="mt-1.5 text-xs text-[var(--rg-secondary,#526879)]">
                      External NOAA CFSv2 v5 90%-probability outlook map ({outlook.resolution}).
                    </figcaption>
                  </figure>
                )}

                <p className="max-w-[72ch] text-xs leading-relaxed text-[var(--rg-secondary,#526879)]">
                  {outlook.disclaimer}
                </p>

                {outlook.warnings.length > 0 && (
                  <ul className="space-y-1 text-xs text-[var(--rg-attention,#A65B13)]">
                    {outlook.warnings.map((w, idx) => (
                      <li key={idx}>• {w}</li>
                    ))}
                  </ul>
                )}
              </div>
            ) : null}
          </div>

          <a
            href={
              outlook?.productPageUrl ??
              'https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/index_all.php'
            }
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex min-h-[36px] items-center justify-center gap-2 rounded-md border border-[var(--rg-primary-ink,#066D70)] bg-[var(--rg-panel,#FFFFFF)] px-3.5 py-2 text-xs font-medium text-[var(--rg-primary-ink,#066D70)] hover:bg-[var(--rg-surface-muted,#EDF2F6)]"
          >
            Open official NOAA CRW 4-Month Outlook
            <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
          </a>
        </section>
      </div>
    </div>
  );
}
