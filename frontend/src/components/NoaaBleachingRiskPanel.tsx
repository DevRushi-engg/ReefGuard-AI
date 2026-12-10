import { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Database,
  Info,
  MapPin,
  Play,
  ShieldAlert,
} from 'lucide-react';
import { ApiError } from '../lib/api';
import type { ClassificationMetrics, CvFoldMetricsSummary } from '../lib/v03_bleaching';
import {
  assessNoaaBleachingRisk,
  fetchNoaaBleachingModelInfo,
  type NoaaBleachingAssessResponse,
  type NoaaBleachingModelInfoResponse,
} from '../lib/v03_bleaching_noaa';
import { ErrorAlert } from './ErrorAlert';

interface NoaaBleachingRiskPanelProps {
  enabled: boolean;
}

type BenchmarkTab = 'cv5' | 'holdout' | 'chrono' | 'indian_holdout' | 'indian_cv';

function getDefaultAssessmentDateUtc(): string {
  // NOAA CRW v3.1 near-real-time products typically lag UTC today by 1-3 days.
  const d = new Date(Date.now() - 3 * 24 * 60 * 60 * 1000);
  return d.toISOString().slice(0, 10);
}

function HoldoutMetricRow({
  label,
  metrics,
  highlight = false,
}: {
  label: string;
  metrics: ClassificationMetrics;
  highlight?: boolean;
}) {
  return (
    <tr className={highlight ? 'bg-[#F0F9FA] font-medium text-[#102D3B]' : 'text-[#172D3B]'}>
      <td className="px-2.5 py-1.5 text-xs">{label}</td>
      <td className="px-2 py-1.5 text-right font-mono text-xs tabular-nums">
        {metrics.accuracy.toFixed(3)}
      </td>
      <td className="px-2 py-1.5 text-right font-mono text-xs tabular-nums">
        {metrics.macro_f1.toFixed(3)}
      </td>
      <td className="px-2 py-1.5 text-right font-mono text-xs tabular-nums">
        {metrics.positive_f1.toFixed(3)}
      </td>
      <td className="px-2 py-1.5 text-right font-mono text-xs tabular-nums">
        {metrics.roc_auc !== null ? metrics.roc_auc.toFixed(3) : '—'}
      </td>
      <td className="px-2 py-1.5 text-right font-mono text-xs tabular-nums">
        {metrics.pr_auc !== null ? metrics.pr_auc.toFixed(3) : '—'}
      </td>
      <td className="px-2 py-1.5 text-right font-mono text-xs tabular-nums">
        {metrics.brier_score.toFixed(3)}
      </td>
    </tr>
  );
}

function CvMetricRow({
  label,
  metrics,
  highlight = false,
}: {
  label: string;
  metrics: CvFoldMetricsSummary;
  highlight?: boolean;
}) {
  return (
    <tr className={highlight ? 'bg-[#F0F9FA] font-medium text-[#102D3B]' : 'text-[#172D3B]'}>
      <td className="px-2.5 py-1.5 text-xs">{label}</td>
      <td className="px-2 py-1.5 text-right font-mono text-xs tabular-nums">
        {metrics.accuracy_mean.toFixed(3)}
      </td>
      <td className="px-2 py-1.5 text-right font-mono text-xs tabular-nums">
        {metrics.macro_f1_mean.toFixed(3)}
      </td>
      <td className="px-2 py-1.5 text-right font-mono text-xs tabular-nums">
        {metrics.positive_f1_mean.toFixed(3)}
      </td>
      <td className="px-2 py-1.5 text-right font-mono text-xs tabular-nums">
        {metrics.roc_auc_mean.toFixed(3)} ± {metrics.roc_auc_std.toFixed(3)}
      </td>
      <td className="px-2 py-1.5 text-right font-mono text-xs tabular-nums">
        {metrics.pr_auc_mean.toFixed(3)}
      </td>
      <td className="px-2 py-1.5 text-right font-mono text-xs tabular-nums">
        {metrics.brier_score_mean.toFixed(3)}
      </td>
    </tr>
  );
}

export function NoaaBleachingRiskPanel({ enabled }: NoaaBleachingRiskPanelProps) {
  const [modelInfo, setModelInfo] = useState<NoaaBleachingModelInfoResponse | null>(null);
  const [loadingInfo, setLoadingInfo] = useState(false);
  const [infoError, setInfoError] = useState<ApiError | Error | null>(null);

  const [latInput, setLatInput] = useState('10.325');
  const [lonInput, setLonInput] = useState('72.875');
  const [dateInput, setDateInput] = useState<string>(() => getDefaultAssessmentDateUtc());
  const [useCache, setUseCache] = useState(true);
  const [activePresetId, setActivePresetId] = useState<string>('lakshadweep');

  const [benchmarkTab, setBenchmarkTab] = useState<BenchmarkTab>('holdout');
  const [assessing, setAssessing] = useState(false);
  const [assessError, setAssessError] = useState<ApiError | Error | null>(null);
  const [assessResult, setAssessResult] = useState<NoaaBleachingAssessResponse | null>(null);

  useEffect(() => {
    if (!enabled) {
      return;
    }
    const ctrl = new AbortController();
    setLoadingInfo(true);
    setInfoError(null);
    fetchNoaaBleachingModelInfo(ctrl.signal)
      .then((info) => {
        setModelInfo(info);
        if (info.presetLocations.length > 0) {
          const first = info.presetLocations[0];
          setActivePresetId(first.id);
          setLatInput(String(first.latitudeDeg));
          setLonInput(String(first.longitudeDeg));
        }
      })
      .catch((err) => {
        if (!ctrl.signal.aborted) {
          setInfoError(err instanceof Error ? err : new Error('Failed to load NOAA CRW model info.'));
        }
      })
      .finally(() => {
        if (!ctrl.signal.aborted) {
          setLoadingInfo(false);
        }
      });
    return () => ctrl.abort();
  }, [enabled]);

  if (!enabled) {
    return null;
  }

  const handleSelectPreset = (presetId: string) => {
    const preset = modelInfo?.presetLocations.find((p) => p.id === presetId);
    if (!preset) return;
    setActivePresetId(preset.id);
    setLatInput(String(preset.latitudeDeg));
    setLonInput(String(preset.longitudeDeg));
    setAssessError(null);
  };

  const handleRunAssessment = async () => {
    const lat = Number(latInput.trim());
    const lon = Number(lonInput.trim());
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
      setAssessError(new Error('Latitude and longitude must be finite decimal numbers.'));
      return;
    }
    const trimmedDate = dateInput.trim();
    if (!trimmedDate) {
      setAssessError(new Error('Assessment date (YYYY-MM-DD) is required.'));
      return;
    }

    setAssessing(true);
    setAssessError(null);
    try {
      const resp = await assessNoaaBleachingRisk({
        latitudeDeg: lat,
        longitudeDeg: lon,
        assessmentDate: trimmedDate,
        useCache,
      });
      setAssessResult(resp);
    } catch (err) {
      setAssessResult(null);
      setAssessError(
        err instanceof Error ? err : new Error('Operational NOAA CRW assessment failed.'),
      );
    } finally {
      setAssessing(false);
    }
  };

  if (loadingInfo) {
    return (
      <section
        aria-label="Operational NOAA CRW v3.1 bleaching risk"
        className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5"
      >
        <p className="text-xs text-[var(--rg-secondary,#526879)]">
          Loading Operational NOAA CRW v3.1 XGBoost + TreeExplainer SHAP module…
        </p>
      </section>
    );
  }

  if (infoError || !modelInfo) {
    return (
      <section
        aria-label="Operational NOAA CRW v3.1 bleaching risk"
        className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5"
      >
        <ErrorAlert
          title="Operational NOAA CRW Bleaching Risk Unavailable"
          error={infoError ?? 'NOAA CRW v3.1 model artifacts are unavailable.'}
        />
      </section>
    );
  }

  const cv5 = modelInfo.siteGroupedEvaluation.group_kfold_5 ?? {};
  const holdoutMetrics = modelInfo.siteGroupedEvaluation.site_holdout_80_20?.metrics ?? {};
  const chronoMetrics = modelInfo.chronologicalEvaluation.test_site_disjoint_ge_2016 ?? {};
  const indianHoldout = modelInfo.indianRegionEvaluation.global_holdout_evaluated_on_unseen_indian_sites;
  const indianCv = modelInfo.indianRegionEvaluation.indian_region_5fold_group_cv;
  const indianHoldoutCount = indianHoldout?.n_events;
  const indianCvCount =
    indianCv?.n_events ?? modelInfo.indianRegionEvaluation.total_indian_region_matched_events;

  const lstmDecision = modelInfo.lstmFeasibilityVerdict.empirical_verdict?.decision ?? null;
  const lstmReasons = modelInfo.lstmFeasibilityVerdict.empirical_verdict?.reasons ?? [];
  const densityAudit = modelInfo.lstmFeasibilityVerdict.longitudinal_survey_density_audit;
  const leadExperiments = modelInfo.lstmFeasibilityVerdict.lead_time_crw_forecasting_experiments;

  const maxAbsShap = assessResult
    ? Math.max(0.05, ...assessResult.contributions.slice(0, 12).map((c) => c.absShapValue))
    : 1;

  const riskBadgeClass =
    assessResult?.riskCategory === 'high'
      ? 'bg-[var(--rg-alert-bg,#FDF2F2)] text-[var(--rg-alert,#AD3737)]'
      : assessResult?.riskCategory === 'moderate'
        ? 'bg-[var(--rg-attention-bg,#FDF6EC)] text-[var(--rg-attention,#A65B13)]'
        : 'bg-[var(--rg-surface-muted,#EDF2F6)] text-[var(--rg-primary-ink,#066D70)]';

  return (
    <section
      aria-label="Operational NOAA CRW v3.1 XGBoost + TreeExplainer SHAP"
      className="space-y-5 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5"
    >
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <Activity className="mt-0.5 h-5 w-5 shrink-0 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
          <div>
            <h2 className="text-balance text-base font-semibold text-[var(--rg-text,#172D3B)]">
              Operational NOAA CRW v3.1 Bleaching Risk (XGBoost + TreeExplainer SHAP)
            </h2>
            <p className="max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
              Model <code className="font-mono">{modelInfo.modelId}</code> · 19 shared-contract
              features from 0.05° (5 km) gridded NOAA CRW v3.1 ERDDAP series (never Virtual
              Station .txt aggregates)
            </p>
          </div>
        </div>
        <span className="inline-flex items-center gap-1 rounded-full bg-[var(--rg-surface-muted,#EDF2F6)] px-2.5 py-0.5 text-xs font-semibold text-[var(--rg-primary-ink,#066D70)]">
          <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
          Live Operational · Grid-Cell ERDDAP
        </span>
      </div>

      {/* Live Assessment Form + SHAP Result */}
      <div className="grid gap-4 lg:grid-cols-2">
        {/* Left: Controls */}
        <div className="space-y-3 rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="flex items-center gap-1.5 text-balance text-xs font-semibold uppercase tracking-wide text-[var(--rg-text,#172D3B)]">
              <MapPin className="h-3.5 w-3.5 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
              Query Coordinates &amp; Assessment Date
            </h3>
            <button
              type="button"
              disabled={assessing}
              onClick={handleRunAssessment}
              className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md bg-[var(--rg-primary-ink,#066D70)] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[var(--rg-primary-hover,#05585B)] disabled:opacity-60"
            >
              <Play className="h-3.5 w-3.5" aria-hidden="true" />
              {assessing ? 'Fetching ERDDAP & Explaining…' : 'Run Operational Assessment'}
            </button>
          </div>

          <div className="space-y-1.5">
            <span className="block text-xs font-semibold uppercase tracking-wide text-[var(--rg-secondary,#526879)]">
              Indian Monitoring Region Presets
            </span>
            <div className="flex flex-wrap gap-1.5">
              {modelInfo.presetLocations.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => handleSelectPreset(preset.id)}
                  className={`min-h-[32px] rounded-md border px-2.5 py-1 text-xs font-medium transition ${
                    activePresetId === preset.id
                      ? 'border-[var(--rg-primary-ink,#066D70)] bg-[var(--rg-primary-ink,#066D70)] text-white'
                      : 'border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] text-[var(--rg-text,#172D3B)] hover:border-[var(--rg-primary-ink,#066D70)]'
                  }`}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
            <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
              <span>Latitude (°N/°S)</span>
              <input
                type="text"
                inputMode="decimal"
                aria-label="Latitude (degrees)"
                value={latInput}
                onChange={(e) => {
                  setActivePresetId('');
                  setLatInput(e.target.value);
                }}
                className="mt-1 min-h-[36px] w-full rounded-md border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 font-mono text-xs text-[var(--rg-text,#172D3B)]"
              />
            </label>

            <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
              <span>Longitude (°E/°W)</span>
              <input
                type="text"
                inputMode="decimal"
                aria-label="Longitude (degrees)"
                value={lonInput}
                onChange={(e) => {
                  setActivePresetId('');
                  setLonInput(e.target.value);
                }}
                className="mt-1 min-h-[36px] w-full rounded-md border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 font-mono text-xs text-[var(--rg-text,#172D3B)]"
              />
            </label>

            <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
              <span>Assessment Date (UTC)</span>
              <input
                type="date"
                aria-label="Assessment Date (UTC)"
                value={dateInput}
                onChange={(e) => setDateInput(e.target.value)}
                className="mt-1 min-h-[36px] w-full rounded-md border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 font-mono text-xs text-[var(--rg-text,#172D3B)]"
              />
            </label>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--rg-secondary,#526879)]">
            <label className="inline-flex min-h-[24px] items-center gap-1.5">
              <input
                type="checkbox"
                checked={useCache}
                onChange={(e) => setUseCache(e.target.checked)}
                className="rounded border-[var(--rg-border,#DCE5EB)]"
              />
              <span>Use validated local ERDDAP grid cache</span>
            </label>
            <span>Default date = UTC today − 3d for CRW satellite latency</span>
          </div>

          {assessError && (
            <ErrorAlert
              title="NOAA CRW Grid Assessment Rejected / Unavailable"
              error={assessError}
              onRetry={handleRunAssessment}
              retryLabel="Retry Assessment"
            />
          )}
        </div>

        {/* Right: SHAP & Provenance Output */}
        <div className="space-y-3 rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-balance text-xs font-semibold uppercase tracking-wide text-[var(--rg-text,#172D3B)]">
              Assessment Output &amp; TreeExplainer SHAP
            </h3>
            {assessResult && (
              <span
                className={`rounded-full px-2.5 py-0.5 text-xs font-semibold uppercase ${riskBadgeClass}`}
              >
                {assessResult.riskCategory} risk · Label {assessResult.predictedLabel} (≥{' '}
                {assessResult.decisionThreshold.toFixed(1)})
              </span>
            )}
          </div>

          {!assessResult ? (
            <p className="max-w-[72ch] text-xs leading-relaxed text-[var(--rg-secondary,#526879)]">
              Select a monitoring region preset or enter reef coordinates and an assessment date,
              then click <strong>Run Operational Assessment</strong> to query live/cached NOAA CRW
              v3.1 5 km grid cells, verify ocean pixel coverage and 84-day history, and compute
              exact TreeExplainer SHAP log-odds contributions.
            </p>
          ) : (
            <div className="space-y-3">
              {/* Summary Strip */}
              <div className="grid grid-cols-2 gap-2 rounded-md bg-[var(--rg-panel,#FFFFFF)] p-2.5 text-xs sm:grid-cols-4">
                <div>
                  <div className="text-xs text-[var(--rg-secondary,#526879)]">Predicted Prob</div>
                  <div className="font-mono text-sm font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                    {(assessResult.predictedProbability * 100).toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div className="text-xs text-[var(--rg-secondary,#526879)]">Raw Margin</div>
                  <div className="font-mono font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                    {assessResult.rawMargin.toFixed(3)}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-[var(--rg-secondary,#526879)]">Base + Sum(SHAP)</div>
                  <div className="font-mono font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                    {(assessResult.shapBaseValue + assessResult.shapSum).toFixed(3)}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-[var(--rg-secondary,#526879)]">Additivity Err</div>
                  <div className="font-mono font-semibold text-[var(--rg-primary-ink,#066D70)] tabular-nums">
                    {assessResult.additivityError.toExponential(2)}
                  </div>
                </div>
              </div>

              {/* Key Thermal Snapshot */}
              <div className="grid grid-cols-2 gap-2 rounded-md bg-[var(--rg-panel,#FFFFFF)] p-2.5 text-xs sm:grid-cols-4">
                <div>
                  <span className="text-[var(--rg-secondary,#526879)]">SST (t)</span>
                  <div className="font-mono font-semibold text-[var(--rg-text,#172D3B)]">
                    {assessResult.computedFeatures.sst_c?.toFixed(2)} °C
                  </div>
                </div>
                <div>
                  <span className="text-[var(--rg-secondary,#526879)]">SSTA (t)</span>
                  <div className="font-mono font-semibold text-[var(--rg-text,#172D3B)]">
                    {assessResult.computedFeatures.ssta_c >= 0 ? '+' : ''}
                    {assessResult.computedFeatures.ssta_c?.toFixed(2)} °C
                  </div>
                </div>
                <div>
                  <span className="text-[var(--rg-secondary,#526879)]">HotSpot (t)</span>
                  <div className="font-mono font-semibold text-[var(--rg-text,#172D3B)]">
                    {assessResult.computedFeatures.hotspot_c?.toFixed(2)} °C
                  </div>
                </div>
                <div>
                  <span className="text-[var(--rg-secondary,#526879)]">DHW (t) / 84d Max</span>
                  <div className="font-mono font-semibold text-[var(--rg-text,#172D3B)]">
                    {assessResult.computedFeatures.dhw_c_weeks?.toFixed(2)} /{' '}
                    {assessResult.computedFeatures.dhw_max_84d?.toFixed(2)} °C-w
                  </div>
                </div>
              </div>

              {/* Top SHAP Contributions */}
              <div className="space-y-1.5">
                {assessResult.contributions.slice(0, 10).map((c) => {
                  const pct = Math.min(100, (c.absShapValue / maxAbsShap) * 100);
                  const isPos = c.shapValue >= 0;
                  return (
                    <div key={c.feature} className="space-y-0.5 text-xs">
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate font-medium text-[var(--rg-text,#172D3B)]" title={c.description}>
                          {c.feature}{' '}
                          <span className="font-mono text-xs text-[var(--rg-secondary,#526879)]">
                            = {c.value === null ? 'NaN' : c.value.toFixed(3)} {c.unit}
                          </span>
                        </span>
                        <span
                          className={`font-mono text-xs font-semibold tabular-nums ${
                            isPos ? 'text-[#B91C1C]' : 'text-[var(--rg-primary-ink,#066D70)]'
                          }`}
                        >
                          {c.shapValue >= 0 ? '+' : ''}
                          {c.shapValue.toFixed(3)}
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded bg-[var(--rg-surface-muted,#EDF2F6)]">
                        <div
                          className={`h-full rounded ${isPos ? 'bg-[#DC2626]' : 'bg-[var(--rg-primary,#087F83)]'}`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Input Provenance */}
              <div className="rounded-md bg-[var(--rg-panel,#FFFFFF)] p-2.5 text-xs text-[var(--rg-secondary,#526879)]">
                <div className="mb-1 flex items-center gap-1 font-semibold text-[var(--rg-text,#172D3B)]">
                  <Database className="h-3.5 w-3.5 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
                  ERDDAP Grid Input Provenance
                </div>
                <dl className="grid grid-cols-1 gap-1 sm:grid-cols-2">
                  <div>
                    <dt className="inline font-medium text-[var(--rg-text,#172D3B)]">Server:</dt>{' '}
                    <dd className="inline">
                      <code className="break-all">{assessResult.inputProvenance.erddapServer}</code>
                    </dd>
                  </div>
                  <div>
                    <dt className="inline font-medium text-[var(--rg-text,#172D3B)]">Datasets:</dt>{' '}
                    <dd className="inline">
                      <code>{assessResult.inputProvenance.erddapDatasetIds.join(', ')}</code>
                    </dd>
                  </div>
                  <div>
                    <dt className="inline font-medium text-[var(--rg-text,#172D3B)]">Snapped 0.05° Grid:</dt>{' '}
                    <dd className="inline font-mono">
                      ({assessResult.inputProvenance.matchedGridLat.toFixed(3)},{' '}
                      {assessResult.inputProvenance.matchedGridLon.toFixed(3)}) ·{' '}
                      {assessResult.inputProvenance.gridDistanceKm.toFixed(2)} km
                    </dd>
                  </div>
                  <div>
                    <dt className="inline font-medium text-[var(--rg-text,#172D3B)]">History &amp; Cache:</dt>{' '}
                    <dd className="inline font-mono">
                      {assessResult.inputProvenance.historyDaysUsed}/90d (84d:{' '}
                      {assessResult.inputProvenance.validDays84d}/84) ·{' '}
                      {assessResult.inputProvenance.cacheHit ? 'cache hit' : 'live ERDDAP'}
                    </dd>
                  </div>
                  <div>
                    <dt className="inline font-medium text-[var(--rg-text,#172D3B)]">Assessment Date:</dt>{' '}
                    <dd className="inline font-mono">
                      {assessResult.inputProvenance.assessmentDate}
                    </dd>
                  </div>
                  <div>
                    <dt className="inline font-medium text-[var(--rg-text,#172D3B)]">Fetched At (UTC):</dt>{' '}
                    <dd className="inline font-mono">
                      {assessResult.inputProvenance.fetchedAt}
                    </dd>
                  </div>
                  <div className="sm:col-span-2">
                    <dt className="inline font-medium text-[var(--rg-text,#172D3B)]">Model Version / SHA-256:</dt>{' '}
                    <dd className="inline font-mono" title={assessResult.modelSha256}>
                      {`${assessResult.modelId} (${assessResult.modelSha256.slice(0, 12)}…)`}
                    </dd>
                  </div>
                </dl>
              </div>

              {assessResult.warnings.length > 0 && (
                <ul className="list-disc space-y-1 pl-4 text-xs text-[var(--rg-secondary,#526879)]">
                  {assessResult.warnings.map((w, idx) => (
                    <li key={idx}>{w}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Benchmark Evaluation Table (Global + Indian Subset) */}
      <div className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="flex items-center gap-1.5 text-balance text-xs font-semibold uppercase tracking-wide text-[var(--rg-secondary,#526879)]">
            <BarChart3 className="h-3.5 w-3.5 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
            NOAA CRW v3.1 Benchmark Comparison (Global &amp; Indian-Region Subset)
          </h3>
          <div className="flex flex-wrap items-center gap-1.5">
            {(
              [
                ['holdout', 'Site Holdout 80/20'],
                ['cv5', '5-Fold Site CV'],
                ['chrono', 'Chronological ≥2016'],
                [
                  'indian_holdout',
                  indianHoldoutCount !== undefined
                    ? `Indian Unseen Holdout (n=${indianHoldoutCount})`
                    : 'Indian Unseen Holdout',
                ],
                [
                  'indian_cv',
                  indianCvCount !== undefined
                    ? `Indian 5-Fold CV (n=${indianCvCount})`
                    : 'Indian 5-Fold CV',
                ],
              ] as const
            ).map(([tabId, label]) => (
              <button
                key={tabId}
                type="button"
                onClick={() => setBenchmarkTab(tabId)}
                className={`min-h-[32px] rounded px-2.5 py-1 text-xs font-medium ${
                  benchmarkTab === tabId
                    ? 'bg-[var(--rg-sidebar,#102D43)] text-white'
                    : 'border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] text-[var(--rg-secondary,#526879)] hover:text-[var(--rg-text,#172D3B)]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto border-t border-[var(--rg-border,#DCE5EB)] pt-2">
          <table className="min-w-full divide-y divide-[var(--rg-border,#DCE5EB)]">
            <thead className="bg-[var(--rg-bg,#F4F7FA)]">
              <tr className="text-xs font-semibold uppercase text-[var(--rg-secondary,#526879)]">
                <th className="px-2.5 py-2 text-left">Model</th>
                <th className="px-2 py-2 text-right">Acc</th>
                <th className="px-2 py-2 text-right">Macro F1</th>
                <th className="px-2 py-2 text-right">Pos F1</th>
                <th className="px-2 py-2 text-right">ROC-AUC</th>
                <th className="px-2 py-2 text-right">PR-AUC</th>
                <th className="px-2 py-2 text-right">Brier</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)]">
              {benchmarkTab === 'holdout' && (
                <>
                  {holdoutMetrics.majority_dummy && (
                    <HoldoutMetricRow label="Majority Dummy" metrics={holdoutMetrics.majority_dummy} />
                  )}
                  {holdoutMetrics.logistic_regression && (
                    <HoldoutMetricRow
                      label="Logistic Regression (Median + Scaled)"
                      metrics={holdoutMetrics.logistic_regression}
                    />
                  )}
                  {holdoutMetrics.xgboost_balanced && (
                    <HoldoutMetricRow
                      label="XGBoost Balanced (Operational Model)"
                      metrics={holdoutMetrics.xgboost_balanced}
                      highlight
                    />
                  )}
                </>
              )}
              {benchmarkTab === 'cv5' && (
                <>
                  {cv5.majority_dummy && (
                    <CvMetricRow label="Majority Dummy" metrics={cv5.majority_dummy} />
                  )}
                  {cv5.logistic_regression && (
                    <CvMetricRow
                      label="Logistic Regression (Median + Scaled)"
                      metrics={cv5.logistic_regression}
                    />
                  )}
                  {cv5.xgboost_balanced && (
                    <CvMetricRow
                      label="XGBoost Balanced (Operational Model)"
                      metrics={cv5.xgboost_balanced}
                      highlight
                    />
                  )}
                </>
              )}
              {benchmarkTab === 'chrono' && (
                <>
                  {chronoMetrics.majority_dummy && (
                    <HoldoutMetricRow label="Majority Dummy" metrics={chronoMetrics.majority_dummy} />
                  )}
                  {chronoMetrics.logistic_regression && (
                    <HoldoutMetricRow
                      label="Logistic Regression (Median + Scaled)"
                      metrics={chronoMetrics.logistic_regression}
                    />
                  )}
                  {chronoMetrics.xgboost_balanced && (
                    <HoldoutMetricRow
                      label="XGBoost Balanced (Operational Model)"
                      metrics={chronoMetrics.xgboost_balanced}
                      highlight
                    />
                  )}
                </>
              )}
              {benchmarkTab === 'indian_holdout' && indianHoldout && (
                <>
                  {indianHoldout.logistic_regression && (
                    <HoldoutMetricRow
                      label="Logistic Regression (Unseen Indian Sites)"
                      metrics={indianHoldout.logistic_regression}
                    />
                  )}
                  {indianHoldout.xgboost_balanced && (
                    <HoldoutMetricRow
                      label="XGBoost Balanced (Global Model on Unseen Indian Sites)"
                      metrics={indianHoldout.xgboost_balanced}
                      highlight
                    />
                  )}
                </>
              )}
              {benchmarkTab === 'indian_cv' && indianCv && (
                <>
                  {indianCv.majority_dummy && (
                    <CvMetricRow label="Majority Dummy" metrics={indianCv.majority_dummy} />
                  )}
                  {indianCv.logistic_regression && (
                    <CvMetricRow
                      label="Logistic Regression (Indian 5-Fold Site CV)"
                      metrics={indianCv.logistic_regression}
                    />
                  )}
                  {indianCv.xgboost_balanced && (
                    <CvMetricRow
                      label="XGBoost Balanced (Indian 5-Fold Site CV)"
                      metrics={indianCv.xgboost_balanced}
                      highlight
                    />
                  )}
                </>
              )}
            </tbody>
          </table>
        </div>

        {modelInfo.indianRegionEvaluation.caveat && (
          <div className="flex items-start gap-2 rounded-lg bg-[var(--rg-attention-bg,#FDF6EC)] p-3 text-xs text-[#78350F]">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--rg-attention,#A65B13)]" aria-hidden="true" />
            <span className="max-w-[72ch]">
              <strong>Indian-Region Small-Sample Caveat:</strong>{' '}
              {modelInfo.indianRegionEvaluation.caveat}
            </span>
          </div>
        )}
      </div>

      {/* Honest LSTM Future Bleaching Investigation Disclosure */}
      <div className="space-y-2.5 rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="flex items-center gap-1.5 text-balance text-xs font-semibold text-[var(--rg-text,#172D3B)]">
            <ShieldAlert className="h-4 w-4 shrink-0 text-[var(--rg-attention,#A65B13)]" aria-hidden="true" />
            Future Bleaching Forecast Investigation (LSTM Gate)
          </h3>
          {lstmDecision && (
            <span className="rounded-full bg-[var(--rg-attention-bg,#FDF6EC)] px-2.5 py-0.5 font-mono text-xs font-semibold text-[var(--rg-attention,#A65B13)]">
              {lstmDecision}
            </span>
          )}
        </div>

        {densityAudit && (
          <p className="max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
            Longitudinal survey audit across{' '}
            <strong className="text-[var(--rg-text,#172D3B)]">
              {densityAudit.global_unique_sites !== undefined
                ? densityAudit.global_unique_sites.toLocaleString()
                : '—'}
            </strong>{' '}
            unique BCO-DMO sites:{' '}
            <strong className="text-[var(--rg-text,#172D3B)]">
              {densityAudit.single_visit_sites_pct !== undefined
                ? densityAudit.single_visit_sites_pct.toFixed(2)
                : '—'}
              %
            </strong>{' '}
            have only a single recorded survey and repeat sites have a median inter-visit gap of{' '}
            <strong className="text-[var(--rg-text,#172D3B)]">
              {densityAudit.repeat_gap_days_median !== undefined
                ? densityAudit.repeat_gap_days_median.toFixed(0)
                : '—'}{' '}
              days
            </strong>
            . Existing <code>SstForecastService</code> remains strictly scoped to NOAA SST
            trajectory forecasting (7/14/30d).
          </p>
        )}

        {leadExperiments && (
          <div className="grid gap-2 sm:grid-cols-3">
            {(['lead_7d', 'lead_14d', 'lead_30d'] as const).map((k) => {
              const exp = leadExperiments[k];
              if (!exp) return null;
              return (
                <div
                  key={k}
                  className="rounded-lg bg-[var(--rg-panel,#FFFFFF)] px-3 py-2 text-xs"
                >
                  <div className="font-semibold text-[var(--rg-text,#172D3B)]">
                    +{exp.horizon_days}d Lead (n={exp.n_test})
                  </div>
                  <div className="mt-0.5 font-mono text-[var(--rg-secondary,#526879)]">
                    XGBoost ROC-AUC:{' '}
                    <strong className="text-[var(--rg-primary-ink,#066D70)]">
                      {exp.xgboost_at_t_minus_h?.roc_auc?.toFixed(3) ?? '—'}
                    </strong>
                  </div>
                  <div className="font-mono text-[var(--rg-secondary,#526879)]">
                    LSTM 60d ROC-AUC:{' '}
                    <strong className="text-[var(--rg-text,#172D3B)]">
                      {exp.lstm_60d_sequence_at_t_minus_h?.roc_auc?.toFixed(3) ?? '—'}
                    </strong>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {lstmReasons.length > 0 && (
          <ul className="max-w-[72ch] list-disc space-y-0.5 pl-4 text-xs text-[var(--rg-secondary,#526879)]">
            {lstmReasons.map((r, i) => (
              <li key={i}>{r}</li>
            ))}
          </ul>
        )}
      </div>

      {/* Limitations & Disclaimer */}
      <div className="space-y-1.5 border-t border-[var(--rg-border,#DCE5EB)] pt-3 text-xs text-[var(--rg-secondary,#526879)]">
        {modelInfo.limitations.length > 0 && (
          <div className="flex items-start gap-1.5">
            <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
            <ul className="max-w-[72ch] list-disc space-y-0.5 pl-3">
              {modelInfo.limitations.map((lim, idx) => (
                <li key={idx}>{lim}</li>
              ))}
            </ul>
          </div>
        )}
        <p className="max-w-[72ch]">{modelInfo.disclaimer}</p>
      </div>
    </section>
  );
}
