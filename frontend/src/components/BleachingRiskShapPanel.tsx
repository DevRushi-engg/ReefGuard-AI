import { useEffect, useState } from 'react';
import { AlertTriangle, BarChart3, FlaskConical, Play, ShieldAlert } from 'lucide-react';
import {
  explainBleachingRisk,
  fetchBleachingEvaluation,
  type BleachingRiskEvaluationResponse,
  type BleachingRiskExplainResponse,
  type ClassificationMetrics,
} from '../lib/v03_bleaching';
import { AuthorizedImage } from './AuthorizedImage';

interface BleachingRiskShapPanelProps {
  enabled: boolean;
}

const KEY_INPUT_FEATURES = [
  'Depth_m',
  'Temperature_Kelvin',
  'ClimSST',
  'SSTA',
  'SSTA_DHW',
  'SSTA_Frequency',
  'TSA',
  'TSA_DHW',
  'Cyclone_Frequency',
  'Turbidity',
  'Distance_to_Shore',
  'Windspeed',
  'Latitude_Degrees',
  'Longitude_Degrees',
  'Date_Month',
];

function MetricRow({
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

export function BleachingRiskShapPanel({ enabled }: BleachingRiskShapPanelProps) {
  const [evaluation, setEvaluation] = useState<BleachingRiskEvaluationResponse | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const [selectedSampleId, setSelectedSampleId] = useState<string>('');
  const [featureDraft, setFeatureDraft] = useState<Record<string, string>>({});
  const [explaining, setExplaining] = useState(false);
  const [explainError, setExplainError] = useState<string | null>(null);
  const [explainResult, setExplainResult] = useState<BleachingRiskExplainResponse | null>(null);
  const [splitTab, setSplitTab] = useState<'site' | 'chrono'>('site');

  useEffect(() => {
    if (!enabled) {
      return;
    }
    const ctrl = new AbortController();
    setLoading(true);
    setLoadError(null);
    fetchBleachingEvaluation(ctrl.signal)
      .then((data) => {
        setEvaluation(data);
        if (data.heldoutSamples.length > 0) {
          const first = data.heldoutSamples[0];
          setSelectedSampleId(first.sampleId);
          const draft: Record<string, string> = {};
          for (const item of data.featureSchema) {
            const val = first.features[item.name];
            draft[item.name] = val === null || val === undefined ? '' : String(val);
          }
          setFeatureDraft(draft);
        }
      })
      .catch((err) => {
        if (!ctrl.signal.aborted) {
          setLoadError(err instanceof Error ? err.message : 'Failed to load evaluation.');
        }
      })
      .finally(() => {
        if (!ctrl.signal.aborted) {
          setLoading(false);
        }
      });
    return () => ctrl.abort();
  }, [enabled]);

  if (!enabled) {
    return null;
  }

  const handleSampleSelect = (sampleId: string) => {
    setSelectedSampleId(sampleId);
    setExplainError(null);
    if (!evaluation) return;
    const found = evaluation.heldoutSamples.find((s) => s.sampleId === sampleId);
    if (!found) return;
    const draft: Record<string, string> = {};
    for (const item of evaluation.featureSchema) {
      const val = found.features[item.name];
      draft[item.name] = val === null || val === undefined ? '' : String(val);
    }
    setFeatureDraft(draft);
  };

  const handleExplain = async () => {
    if (!evaluation) return;
    setExplaining(true);
    setExplainError(null);
    try {
      const featuresPayload: Record<string, number | null> = {};
      for (const item of evaluation.featureSchema) {
        const raw = (featureDraft[item.name] ?? '').trim();
        if (raw === '') {
          featuresPayload[item.name] = null;
        } else {
          const parsed = Number(raw);
          if (!Number.isFinite(parsed)) {
            throw new Error(`Invalid numeric value for ${item.name}.`);
          }
          featuresPayload[item.name] = parsed;
        }
      }
      const resp = await explainBleachingRisk({
        sampleId: selectedSampleId || null,
        features: featuresPayload,
      });
      setExplainResult(resp);
    } catch (err) {
      setExplainError(err instanceof Error ? err.message : 'SHAP explanation failed.');
    } finally {
      setExplaining(false);
    }
  };

  if (loading) {
    return (
      <section
        aria-label="XGBoost bleaching research evaluation"
        className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5"
      >
        <p className="text-xs text-[var(--rg-secondary,#526879)]">Loading BCO-DMO 773466 XGBoost + SHAP evaluation…</p>
      </section>
    );
  }

  if (loadError || !evaluation) {
    return (
      <section
        aria-label="XGBoost bleaching research evaluation"
        className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5"
      >
        <p role="alert" className="text-xs font-medium text-[var(--rg-alert,#AD3737)]">
          {loadError || 'Bleaching risk research evaluation artifacts are unavailable.'}
        </p>
      </section>
    );
  }

  const activeMetrics =
    splitTab === 'site'
      ? evaluation.siteGroupedEvaluation.site_holdout_80_20.metrics
      : evaluation.chronologicalEvaluation.test_site_disjoint_2016_2020;

  const maxAbsShap = explainResult
    ? Math.max(0.05, ...explainResult.contributions.slice(0, 10).map((c) => c.absShapValue))
    : 1;

  return (
    <section
      aria-label="XGBoost bleaching research evaluation and TreeExplainer SHAP"
      className="space-y-4 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          <FlaskConical className="h-4 w-4 shrink-0 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
          <div>
            <h3 className="text-balance text-sm font-semibold text-[var(--rg-text,#172D3B)]">
              XGBoost Bleaching Model &amp; TreeExplainer SHAP (Research Evaluation Module)
            </h3>
            <p className="max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
              BCO-DMO 773466 (CC-BY-4.0) · {evaluation.datasetSummary.deduplicated_events.toLocaleString()} deduplicated{' '}
              <code>(Site_ID, Date)</code> events · Target: Mean Bleaching &ge; 10%
            </p>
          </div>
        </div>
        <span className="inline-flex items-center gap-1 rounded-full bg-[var(--rg-attention-bg,#FDF6EC)] px-2.5 py-0.5 text-xs font-semibold text-[var(--rg-attention,#A65B13)]">
          <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />
          Research-Only · Not Live Station Integrated
        </span>
      </div>

      <div className="rounded-lg bg-[var(--rg-attention-bg,#FDF6EC)] p-3 text-xs text-[#78350F]">
        <div className="flex items-start gap-2">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--rg-attention,#A65B13)]" aria-hidden="true" />
          <div className="space-y-1">
            <p className="font-semibold">
              Live Indian NOAA Virtual Station Gate: {evaluation.liveIntegrationGate.status}
            </p>
            <p className="max-w-[72ch]">{evaluation.liveIntegrationGate.reason}</p>
          </div>
        </div>
      </div>

      <div className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h4 className="flex items-center gap-1.5 text-balance text-xs font-semibold uppercase tracking-wide text-[var(--rg-secondary,#526879)]">
            <BarChart3 className="h-3.5 w-3.5 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
            Leak-Free Held-Out Benchmark vs Baselines
          </h4>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setSplitTab('site')}
              className={`min-h-[32px] rounded px-2.5 py-1 text-xs font-medium ${
                splitTab === 'site'
                  ? 'bg-[var(--rg-sidebar,#102D43)] text-white'
                  : 'border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] text-[var(--rg-secondary,#526879)] hover:text-[var(--rg-text,#172D3B)]'
              }`}
            >
              Site-Grouped 80/20
            </button>
            <button
              type="button"
              onClick={() => setSplitTab('chrono')}
              className={`min-h-[32px] rounded px-2.5 py-1 text-xs font-medium ${
                splitTab === 'chrono'
                  ? 'bg-[var(--rg-sidebar,#102D43)] text-white'
                  : 'border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] text-[var(--rg-secondary,#526879)] hover:text-[var(--rg-text,#172D3B)]'
              }`}
            >
              Chronological &ge;2016 (Site-Disjoint)
            </button>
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
              {activeMetrics.majority_dummy && (
                <MetricRow label="Majority Dummy" metrics={activeMetrics.majority_dummy} />
              )}
              {activeMetrics.logistic_regression && (
                <MetricRow
                  label="Logistic Regression (Median + Scaled)"
                  metrics={activeMetrics.logistic_regression}
                />
              )}
              {activeMetrics.xgboost_balanced && (
                <MetricRow
                  label="XGBoost (hist, scale_pos_weight, native NaN)"
                  metrics={activeMetrics.xgboost_balanced}
                  highlight
                />
              )}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="space-y-3 rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="text-balance text-xs font-semibold text-[var(--rg-text,#172D3B)]">
              Interactive TreeExplainer SHAP Probe
            </h4>
            <button
              type="button"
              disabled={explaining}
              onClick={handleExplain}
              className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md bg-[var(--rg-primary-ink,#066D70)] px-3 py-1.5 text-xs font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)] disabled:opacity-60"
            >
              <Play className="h-3.5 w-3.5" aria-hidden="true" />
              {explaining ? 'Computing SHAP…' : 'Run XGBoost + SHAP'}
            </button>
          </div>

          <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
            <span>Load Held-Out Test Sample</span>
            <select
              value={selectedSampleId}
              onChange={(e) => handleSampleSelect(e.target.value)}
              className="mt-1 min-h-[36px] w-full rounded-md border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] px-2 py-1.5 text-xs text-[var(--rg-text,#172D3B)]"
            >
              {evaluation.heldoutSamples.map((s) => (
                <option key={s.sampleId} value={s.sampleId}>
                  {s.sampleId} · {s.countryName || s.oceanName || 'Unknown'} · Observed{' '}
                  {s.observedPercentBleaching.toFixed(1)}%
                </option>
              ))}
            </select>
          </label>

          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            {KEY_INPUT_FEATURES.map((fname) => (
              <label key={fname} className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
                <span className="block truncate" title={fname}>
                  {fname}
                </span>
                <input
                  type="text"
                  inputMode="decimal"
                  placeholder="missing (NaN)"
                  value={featureDraft[fname] ?? ''}
                  onChange={(e) =>
                    setFeatureDraft((prev) => ({ ...prev, [fname]: e.target.value }))
                  }
                  className="mt-0.5 min-h-[32px] w-full rounded border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] px-2 py-1 font-mono text-xs text-[var(--rg-text,#172D3B)]"
                />
              </label>
            ))}
          </div>

          {explainError && (
            <p role="alert" className="text-xs font-medium text-[var(--rg-alert,#AD3737)]">
              {explainError}
            </p>
          )}
        </div>

        <div className="space-y-3 rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3.5">
          <h4 className="text-balance text-xs font-semibold text-[var(--rg-text,#172D3B)]">
            Per-Prediction SHAP Contributions
          </h4>
          {!explainResult ? (
            <p className="max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
              Select a held-out test sample or adjust predictors on the left, then click{' '}
              <strong>Run XGBoost + SHAP</strong> to verify TreeExplainer log-odds contributions.
            </p>
          ) : (
            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-2 rounded-md bg-[var(--rg-panel,#FFFFFF)] p-2.5 text-xs sm:grid-cols-4">
                <div>
                  <div className="text-xs text-[var(--rg-secondary,#526879)]">Predicted Prob</div>
                  <div className="font-mono font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                    {(explainResult.predictedProbability * 100).toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div className="text-xs text-[var(--rg-secondary,#526879)]">Raw Margin</div>
                  <div className="font-mono font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                    {explainResult.rawMargin.toFixed(3)}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-[var(--rg-secondary,#526879)]">Base + Sum(SHAP)</div>
                  <div className="font-mono font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                    {(explainResult.shapBaseValue + explainResult.shapSum).toFixed(3)}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-[var(--rg-secondary,#526879)]">Additivity Err</div>
                  <div className="font-mono font-semibold text-[var(--rg-primary-ink,#066D70)] tabular-nums">
                    {explainResult.additivityError.toExponential(2)}
                  </div>
                </div>
              </div>

              <div className="space-y-1.5">
                {explainResult.contributions.slice(0, 10).map((c) => {
                  const pct = Math.min(100, (c.absShapValue / maxAbsShap) * 100);
                  const isPos = c.shapValue >= 0;
                  return (
                    <div key={c.feature} className="space-y-0.5 text-xs">
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate font-medium text-[var(--rg-text,#172D3B)]">
                          {c.feature}{' '}
                          <span className="font-mono text-xs text-[var(--rg-secondary,#526879)]">
                            = {c.value === null ? 'NaN' : c.value}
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

              {explainResult.warnings.length > 0 && (
                <ul className="max-w-[72ch] list-disc space-y-1 pl-4 text-xs text-[var(--rg-secondary,#526879)]">
                  {explainResult.warnings.map((w, idx) => (
                    <li key={idx}>{w}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>
      </div>

      {Object.keys(evaluation.plotUrls).length > 0 && (
        <div className="grid gap-3 sm:grid-cols-2">
          {evaluation.plotUrls.summary_bar && (
            <figure className="rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-2">
              <figcaption className="mb-1 text-xs font-semibold text-[var(--rg-secondary,#526879)]">
                Global Mean |SHAP| Importance
              </figcaption>
              <AuthorizedImage
                src={evaluation.plotUrls.summary_bar}
                alt="XGBoost global mean absolute SHAP feature importance"
                loading="lazy"
                className="w-full rounded object-contain"
              />
            </figure>
          )}
          {evaluation.plotUrls.waterfall_high_risk && (
            <figure className="rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-2">
              <figcaption className="mb-1 text-xs font-semibold text-[var(--rg-secondary,#526879)]">
                Held-Out High-Risk SHAP Waterfall
              </figcaption>
              <AuthorizedImage
                src={evaluation.plotUrls.waterfall_high_risk}
                alt="TreeExplainer SHAP waterfall plot for a held-out high-risk bleaching sample"
                loading="lazy"
                className="w-full rounded object-contain"
              />
            </figure>
          )}
        </div>
      )}

      <p className="max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">{evaluation.disclaimer}</p>
    </section>
  );
}
