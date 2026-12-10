import { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { PlusCircle, RefreshCw } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AuthorizedImage } from '../components/AuthorizedImage';
import { SingleMetricChart } from '../components/ClimateCharts';
import { ErrorAlert } from '../components/ErrorAlert';
import { LeafletStationMap } from '../components/LeafletStationMap';
import { ProvenanceFootnote } from '../components/ProvenanceFootnote';
import {
  AlertCodeBadge,
  ClassificationBadge,
  ClimateStatusBadge,
  SurveyStatusBadge,
} from '../components/StatusBadge';
import { useAppContext } from '../context/AppContext';
import { ApiError, fetchRegionClimate, fetchSurveys } from '../lib/api';
import { formatNumber, formatUtcTimestamp } from '../lib/noaa';
import type { ClimateResult, SurveyListResponse } from '../types/api';

export function OverviewPage() {
  const { regions, selectedRegionId, setSelectedRegionId, selectedRegion, healthError, reloadSystemState } =
    useAppContext();

  const [days, setDays] = useState<30 | 90>(90);
  const [trendMetric, setTrendMetric] = useState<'sst_c' | 'dhw_c_weeks'>('sst_c');

  const [climateByRegion, setClimateByRegion] = useState<Record<string, ClimateResult | undefined>>({});
  const [climateLoading, setClimateLoading] = useState(false);
  const [climateError, setClimateError] = useState<ApiError | Error | null>(null);

  const [surveysData, setSurveysData] = useState<SurveyListResponse | null>(null);
  const [surveysLoading, setSurveysLoading] = useState(true);
  const [surveysError, setSurveysError] = useState<ApiError | Error | null>(null);

  const [reloadTick, setReloadTick] = useState(0);

  // Fetch cached climate for all regions (for accurate map markers) and full series for active region
  useEffect(() => {
    if (regions.length === 0) return;
    const controller = new AbortController();
    setClimateLoading(true);
    setClimateError(null);

    Promise.all(
      regions.map((r) =>
        fetchRegionClimate(r.id, {
          days: r.id === selectedRegionId ? days : 1,
          signal: controller.signal,
        })
          .then((res) => [r.id, res] as const)
          .catch((err) => {
            if ((err as Error).name === 'AbortError') throw err;
            return [r.id, undefined, err] as const;
          }),
      ),
    )
      .then((results) => {
        if (controller.signal.aborted) return;
        const nextMap: Record<string, ClimateResult | undefined> = {};
        for (const item of results) {
          nextMap[item[0]] = item[1];
          if (item[0] === selectedRegionId && item[2]) {
            setClimateError(item[2] instanceof Error ? item[2] : new Error('Failed to load climate.'));
          }
        }
        setClimateByRegion(nextMap);
      })
      .catch((err) => {
        if ((err as Error).name === 'AbortError') return;
        setClimateError(err instanceof Error ? err : new Error('Failed to load climate data.'));
      })
      .finally(() => {
        if (!controller.signal.aborted) setClimateLoading(false);
      });

    return () => controller.abort();
  }, [regions, selectedRegionId, days, reloadTick]);

  // Fetch recent surveys (up to 50 to compute distribution counts honestly)
  useEffect(() => {
    const controller = new AbortController();
    setSurveysLoading(true);
    setSurveysError(null);

    fetchSurveys({ limit: 50, offset: 0, signal: controller.signal })
      .then((res) => {
        setSurveysData(res);
      })
      .catch((err) => {
        if ((err as Error).name === 'AbortError') return;
        setSurveysError(err instanceof Error ? err : new Error('Failed to load surveys.'));
      })
      .finally(() => {
        if (!controller.signal.aborted) setSurveysLoading(false);
      });

    return () => controller.abort();
  }, [reloadTick]);

  const activeClimate = selectedRegionId ? climateByRegion[selectedRegionId] : undefined;

  const validAnalyses = useMemo(() => {
    if (!surveysData) return [];
    return surveysData.items.filter(
      (s) => s.health?.status === 'complete' && (s.health.rawLabel === 'CORAL' || s.health.rawLabel === 'CORAL_BL'),
    );
  }, [surveysData]);

  const reviewRequiredCount = useMemo(
    () => validAnalyses.filter((s) => s.health?.reviewRequired).length,
    [validAnalyses],
  );

  const distributionData = useMemo(() => {
    if (validAnalyses.length === 0) return [];
    const healthyCount = validAnalyses.filter((s) => s.health?.rawLabel === 'CORAL').length;
    const bleachedCount = validAnalyses.filter((s) => s.health?.rawLabel === 'CORAL_BL').length;
    const denom = validAnalyses.length;
    return [
      {
        name: `Healthy (${healthyCount}/${denom})`,
        count: healthyCount,
        color: '#16734B',
      },
      {
        name: `Bleached (${bleachedCount}/${denom})`,
        count: bleachedCount,
        color: '#A65B13',
      },
    ];
  }, [validAnalyses]);

  const recentSurveys = surveysData?.items.slice(0, 6) ?? [];

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-balance text-2xl font-semibold text-[var(--rg-text,#172D3B)]">
            Operations Overview
          </h1>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-sm text-[var(--rg-secondary,#526879)] tabular-nums">
            <span>
              Active region:{' '}
              <strong className="text-[var(--rg-text,#172D3B)]">
                {selectedRegion?.name ?? (selectedRegionId || 'Loading…')}
              </strong>
            </span>
            <span>·</span>
            <span>
              Observation date:{' '}
              <strong className="text-[var(--rg-text,#172D3B)]">
                {activeClimate?.observationDate ?? selectedRegion?.latestObservationDate ?? '—'}
              </strong>
            </span>
            {activeClimate && (
              <ClimateStatusBadge status={activeClimate.status} delayed={activeClimate.delayed} />
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => {
              reloadSystemState();
              setReloadTick((t) => t + 1);
            }}
            className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] px-3 py-2 text-sm font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-bg,#F4F7FA)]"
          >
            <RefreshCw className="h-4 w-4" aria-hidden="true" />
            Reload status
          </button>
          <Link
            to="/analysis/new"
            className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md bg-[var(--rg-primary-ink,#066D70)] px-4 py-2 text-sm font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)]"
          >
            <PlusCircle className="h-4 w-4" aria-hidden="true" />
            New survey
          </Link>
        </div>
      </div>

      {healthError && (
        <ErrorAlert
          title="Backend health check failed"
          error={healthError}
          onRetry={reloadSystemState}
        />
      )}
      {climateError && (
        <ErrorAlert
          title="Failed to load cached regional climate"
          error={climateError}
          onRetry={() => setReloadTick((t) => t + 1)}
        />
      )}

      {/* 4 KPI Cards (No aggregate reef health score) */}
      <section aria-label="Key operational metrics" className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4">
          <div className="text-xs font-medium uppercase tracking-wide text-[var(--rg-secondary,#526879)]">
            Saved Surveys
          </div>
          <div className="mt-2 text-2xl font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
            {surveysLoading ? '…' : surveysData ? surveysData.total : '—'}
          </div>
          <p className="mt-1 text-xs text-[var(--rg-secondary,#526879)]">
            PostgreSQL persistent survey records
          </p>
        </div>

        <div className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4">
          <div className="text-xs font-medium uppercase tracking-wide text-[var(--rg-secondary,#526879)]">
            Latest Regional SST
          </div>
          <div className="mt-2 text-2xl font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
            {climateLoading && !activeClimate
              ? '…'
              : activeClimate?.latest?.sst_c !== null && activeClimate?.latest?.sst_c !== undefined
              ? `${formatNumber(activeClimate.latest.sst_c, 2)} °C`
              : '—'}
          </div>
          <p className="mt-1 text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
            {activeClimate?.observationDate
              ? `NOAA CRW 5 km obs ${activeClimate.observationDate}`
              : 'No cached NOAA observation'}
          </p>
        </div>

        <div className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4">
          <div className="text-xs font-medium uppercase tracking-wide text-[var(--rg-secondary,#526879)]">
            Degree Heating Weeks
          </div>
          <div className="mt-2 text-2xl font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
            {climateLoading && !activeClimate
              ? '…'
              : activeClimate?.latest?.dhw_c_weeks !== null &&
                activeClimate?.latest?.dhw_c_weeks !== undefined
              ? `${formatNumber(activeClimate.latest.dhw_c_weeks, 2)} °C-w`
              : '—'}
          </div>
          <p className="mt-1 text-xs text-[var(--rg-secondary,#526879)]">
            Cumulative thermal stress{' '}
            <span className="whitespace-nowrap">(90th HS &gt; 1)</span>
          </p>
        </div>

        <div className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4">
          <div className="text-xs font-medium uppercase tracking-wide text-[var(--rg-secondary,#526879)]">
            NOAA Alert Category
          </div>
          <div className="mt-2.5">
            {climateLoading && !activeClimate ? (
              <span className="text-sm text-[var(--rg-secondary,#526879)]">Loading…</span>
            ) : (
              <AlertCodeBadge
                code={activeClimate?.latest?.alert_code}
                label={activeClimate?.latestAlertLabel}
              />
            )}
          </div>
          <p className="mt-2 text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
            {activeClimate?.fetchedAt
              ? `Cached ${formatUtcTimestamp(activeClimate.fetchedAt)}`
              : 'Refresh in Climate view'}
          </p>
        </div>
      </section>

      {/* 12-Col Map (7-col) + Trend Chart (5-col) */}
      <div className="grid gap-6 lg:grid-cols-12">
        <section className="min-w-0 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5 lg:col-span-7">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-balance text-base font-semibold text-[var(--rg-text,#172D3B)]">
                Regional NOAA Virtual Stations
              </h2>
              <p className="max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
                Click a station marker or table row to switch active environmental context.
              </p>
            </div>
            <Link
              to="/map"
              className="inline-flex min-h-[24px] items-center text-xs font-medium text-[var(--rg-primary-ink,#066D70)] hover:text-[var(--rg-primary-hover,#05585B)] hover:underline"
            >
              Full map →
            </Link>
          </div>
          <LeafletStationMap
            regions={regions}
            climateByRegion={climateByRegion}
            selectedRegionId={selectedRegionId}
            onSelectRegion={setSelectedRegionId}
            heightClass="h-[300px]"
          />
          <ProvenanceFootnote
            sourceLabel="NOAA Coral Reef Watch 5 km Virtual Stations"
            sourceUrl={selectedRegion?.sourceUrl}
          />
        </section>

        <section className="min-w-0 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5 lg:col-span-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-balance text-base font-semibold text-[var(--rg-text,#172D3B)]">
                Regional Trend ({days}d)
              </h2>
              <p className="text-xs text-[var(--rg-secondary,#526879)]">
                {selectedRegion?.name ?? 'Select a region'}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => setTrendMetric('sst_c')}
                aria-pressed={trendMetric === 'sst_c'}
                className={`inline-flex min-h-[32px] items-center rounded px-2.5 py-1 text-xs font-medium ${
                  trendMetric === 'sst_c'
                    ? 'bg-[var(--rg-primary-ink,#066D70)] text-white'
                    : 'bg-[var(--rg-bg,#F4F7FA)] text-[var(--rg-secondary,#526879)] hover:text-[var(--rg-text,#172D3B)]'
                }`}
              >
                SST (°C)
              </button>
              <button
                type="button"
                onClick={() => setTrendMetric('dhw_c_weeks')}
                aria-pressed={trendMetric === 'dhw_c_weeks'}
                className={`inline-flex min-h-[32px] items-center rounded px-2.5 py-1 text-xs font-medium ${
                  trendMetric === 'dhw_c_weeks'
                    ? 'bg-[var(--rg-primary-ink,#066D70)] text-white'
                    : 'bg-[var(--rg-bg,#F4F7FA)] text-[var(--rg-secondary,#526879)] hover:text-[var(--rg-text,#172D3B)]'
                }`}
              >
                DHW
              </button>
              <select
                aria-label="Trend window days"
                value={days}
                onChange={(e) => setDays(Number(e.target.value) as 30 | 90)}
                className="min-h-[32px] rounded border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] px-2 py-1 text-xs text-[var(--rg-text,#172D3B)]"
              >
                <option value={30}>30d</option>
                <option value={90}>90d</option>
              </select>
            </div>
          </div>

          <SingleMetricChart
            embedded
            title={trendMetric === 'sst_c' ? 'Sea Surface Temperature (90th HS)' : 'Degree Heating Weeks'}
            unit={trendMetric === 'sst_c' ? '°C' : '°C-weeks'}
            dataKey={trendMetric}
            rows={activeClimate?.rows ?? []}
            color={trendMetric === 'sst_c' ? '#087F83' : '#A65B13'}
            referenceLines={
              trendMetric === 'dhw_c_weeks'
                ? [
                    { y: 4, label: 'Alert 1 (4)', color: '#A65B13' },
                    { y: 8, label: 'Alert 2 (8)', color: '#AD3737' },
                  ]
                : []
            }
            emptyMessage="No cached NOAA rows for this region yet. Use Climate → Refresh from NOAA."
          />
          <ProvenanceFootnote
            sourceLabel={`NOAA CRW (${activeClimate?.parserVersion ?? 'noaa-crw-v1'})`}
            sourceUrl={activeClimate?.sourceUrl ?? selectedRegion?.sourceUrl}
            detail={
              activeClimate?.rawSha256 ? `SHA-256 ${activeClimate.rawSha256.slice(0, 10)}…` : undefined
            }
          />
        </section>
      </div>

      {/* Classification Distribution (Rendered ONLY if valid saved analyses > 0) */}
      {validAnalyses.length > 0 && (
        <section className="min-w-0 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-balance text-base font-semibold text-[var(--rg-text,#172D3B)]">
                Saved Patch Classification Breakdown
              </h2>
              <p className="max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
                Saved local surveys: {surveysData?.total ?? validAnalyses.length} total (showing{' '}
                {validAnalyses.length} recent valid hard-coral analyses across mutually exclusive
                classes; not population reef prevalence).
              </p>
            </div>
            <span className="inline-flex items-center rounded-md bg-[var(--rg-surface-muted,#EDF2F6)] px-2.5 py-1 text-xs font-medium text-[var(--rg-text,#172D3B)] tabular-nums">
              Review required (&lt; 0.70): {reviewRequiredCount} / {validAnalyses.length}
            </span>
          </div>
          <div className="h-36 w-full" role="img" aria-label="Classification breakdown bar chart">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={distributionData} layout="vertical" margin={{ left: 20, right: 20 }}>
                <CartesianGrid stroke="#DCE5EB" strokeDasharray="3 3" />
                <XAxis type="number" allowDecimals={false} tick={{ fontSize: 12, fill: '#526879' }} />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={155}
                  tick={{ fontSize: 12, fill: '#172D3B' }}
                />
                <Tooltip />
                <Bar dataKey="count" isAnimationActive={false} radius={[0, 4, 4, 0]}>
                  {distributionData.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <ProvenanceFootnote sourceLabel="Local M1 ViT saved survey records (non-calibrated softmax)" />
        </section>
      )}

      {/* Regional Station Comparison Strip */}
      {regions.length > 0 && (
        <section className="min-w-0 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-balance text-base font-semibold text-[var(--rg-text,#172D3B)]">
              Regional NOAA Station Comparison
            </h2>
            <Link
              to="/climate"
              className="inline-flex min-h-[24px] items-center text-xs font-medium text-[var(--rg-primary-ink,#066D70)] hover:text-[var(--rg-primary-hover,#05585B)] hover:underline"
            >
              Open Climate Monitor →
            </Link>
          </div>
          <div className="grid gap-3 sm:grid-cols-3">
            {regions.map((r) => {
              const rc = climateByRegion[r.id];
              const isSelected = r.id === selectedRegionId;
              return (
                <button
                  key={r.id}
                  type="button"
                  onClick={() => setSelectedRegionId(r.id)}
                  className={`rounded-lg p-3 text-left transition-colors ${
                    isSelected
                      ? 'bg-[var(--rg-surface-muted,#EDF2F6)] ring-2 ring-[var(--rg-primary,#087F83)]'
                      : 'bg-[var(--rg-bg,#F4F7FA)] hover:bg-[var(--rg-surface-muted,#EDF2F6)]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-[var(--rg-text,#172D3B)]">{r.name}</span>
                    <ClimateStatusBadge status={rc?.status ?? r.status} delayed={rc?.delayed} />
                  </div>
                  <div className="mt-2 grid grid-cols-3 gap-2 text-xs tabular-nums">
                    <div>
                      <div className="text-[var(--rg-secondary,#526879)]">SST</div>
                      <div className="font-medium text-[var(--rg-text,#172D3B)]">
                        {rc?.latest ? `${formatNumber(rc.latest.sst_c, 2)} °C` : '—'}
                      </div>
                    </div>
                    <div>
                      <div className="text-[var(--rg-secondary,#526879)]">DHW</div>
                      <div className="font-medium text-[var(--rg-text,#172D3B)]">
                        {rc?.latest ? `${formatNumber(rc.latest.dhw_c_weeks, 2)}` : '—'}
                      </div>
                    </div>
                    <div>
                      <div className="text-[var(--rg-secondary,#526879)]">Alert</div>
                      <div className="font-medium text-[var(--rg-text,#172D3B)]">
                        {rc?.latest?.alert_code !== null && rc?.latest?.alert_code !== undefined
                          ? `Code ${rc.latest.alert_code}`
                          : '—'}
                      </div>
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </section>
      )}

      {/* Recent Surveys Table */}
      <section className="min-w-0 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-balance text-base font-semibold text-[var(--rg-text,#172D3B)]">Recent Surveys</h2>
          <Link
            to="/history"
            className="inline-flex min-h-[24px] items-center text-xs font-medium text-[var(--rg-primary-ink,#066D70)] hover:text-[var(--rg-primary-hover,#05585B)] hover:underline"
          >
            View all records →
          </Link>
        </div>

        {surveysError ? (
          <ErrorAlert
            title="Could not load surveys"
            error={surveysError}
            onRetry={() => setReloadTick((t) => t + 1)}
          />
        ) : surveysLoading ? (
          <div className="space-y-2 py-4">
            <div className="h-10 animate-pulse rounded bg-[var(--rg-bg,#F4F7FA)]" />
            <div className="h-10 animate-pulse rounded bg-[var(--rg-bg,#F4F7FA)]" />
          </div>
        ) : recentSurveys.length === 0 ? (
          <div className="flex flex-col items-center justify-center rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-8 text-center">
            <p className="text-sm font-medium text-[var(--rg-text,#172D3B)]">No surveys yet.</p>
            <p className="mt-1 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
              Upload a hard-coral patch image to run your first binary classification and NOAA
              context snapshot.
            </p>
            <Link
              to="/analysis/new"
              className="mt-4 inline-flex min-h-[36px] items-center gap-1.5 rounded-md bg-[var(--rg-primary-ink,#066D70)] px-4 py-2 text-sm font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)]"
            >
              <PlusCircle className="h-4 w-4" aria-hidden="true" />
              New survey
            </Link>
          </div>
        ) : (
          <>
            <div className="space-y-3 md:hidden">
              {recentSurveys.map((s) => (
                <Link
                  key={s.id}
                  to={`/history/${s.id}`}
                  className="flex items-start gap-3 rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3 hover:bg-[var(--rg-surface-muted,#EDF2F6)]"
                >
                  <AuthorizedImage
                    src={s.image.cropUrl}
                    alt={`Cropped coral patch for survey ${s.id}`}
                    className="h-12 w-12 shrink-0 rounded bg-[var(--rg-panel,#FFFFFF)] object-cover"
                  />
                  <div className="min-w-0 flex-1 space-y-1 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono font-semibold text-[var(--rg-primary-ink,#066D70)]">
                        {s.id.slice(0, 8)}…
                      </span>
                      <SurveyStatusBadge status={s.status} />
                    </div>
                    <ClassificationBadge
                      rawLabel={s.health?.rawLabel}
                      displayLabel={s.health?.displayLabel}
                      reviewRequired={s.health?.reviewRequired}
                    />
                    <div className="truncate text-[var(--rg-secondary,#526879)]">
                      {s.climate?.stationName ?? s.environmentRegionId ?? 'None'} ·{' '}
                      {formatUtcTimestamp(s.createdAt)}
                    </div>
                  </div>
                </Link>
              ))}
            </div>
            <div className="hidden overflow-x-auto border-t border-[var(--rg-border,#DCE5EB)] md:block">
              <table className="min-w-full divide-y divide-[var(--rg-border,#DCE5EB)] text-left text-xs">
              <thead className="bg-[var(--rg-bg,#F4F7FA)] text-[var(--rg-secondary,#526879)]">
                <tr>
                  <th scope="col" className="px-3 py-2 font-semibold">
                    Patch
                  </th>
                  <th scope="col" className="px-3 py-2 font-semibold">
                    Created (UTC)
                  </th>
                  <th scope="col" className="px-3 py-2 font-semibold">
                    Region
                  </th>
                  <th scope="col" className="px-3 py-2 font-semibold">
                    Classification
                  </th>
                  <th scope="col" className="px-3 py-2 font-semibold">
                    Status
                  </th>
                  <th scope="col" className="px-3 py-2 font-semibold">
                    Record
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--rg-border,#DCE5EB)]">
                {recentSurveys.map((s) => (
                  <tr key={s.id} className="hover:bg-[var(--rg-bg,#F4F7FA)]">
                    <td className="px-3 py-2">
                      <AuthorizedImage
                        src={s.image.cropUrl}
                        alt={`Cropped coral patch for survey ${s.id}`}
                        className="h-10 w-10 rounded object-cover"
                      />
                    </td>
                    <td className="px-3 py-2 text-[var(--rg-text,#172D3B)] tabular-nums">
                      {formatUtcTimestamp(s.createdAt)}
                    </td>
                    <td className="px-3 py-2 text-[var(--rg-secondary,#526879)]">
                      {s.climate?.stationName ?? s.environmentRegionId ?? 'None'}
                    </td>
                    <td className="px-3 py-2">
                      <ClassificationBadge
                        rawLabel={s.health?.rawLabel}
                        displayLabel={s.health?.displayLabel}
                        reviewRequired={s.health?.reviewRequired}
                      />
                    </td>
                    <td className="px-3 py-2">
                      <SurveyStatusBadge status={s.status} />
                    </td>
                    <td className="px-3 py-2">
                      <Link
                        to={`/history/${s.id}`}
                        className="inline-flex min-h-[24px] items-center font-mono text-[var(--rg-primary-ink,#066D70)] hover:text-[var(--rg-primary-hover,#05585B)] hover:underline"
                      >
                        {s.id.slice(0, 8)}…
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
