import { authFetch, buildApiUrl, parseApiError } from './api';

export interface FeatureMetadataItem {
  name: string;
  unit: string;
  description: string;
}

export interface HeldoutSamplePreview {
  sampleId: string;
  siteId: number;
  date: string;
  oceanName?: string | null;
  countryName?: string | null;
  observedPercentBleaching: number;
  observedLabel: number;
  features: Record<string, number | null>;
}

export interface ClassificationMetrics {
  n_samples: number;
  n_positive: number;
  positive_rate: number;
  accuracy: number;
  precision: number;
  recall: number;
  positive_f1: number;
  macro_f1: number;
  roc_auc: number | null;
  pr_auc: number | null;
  brier_score: number;
  confusion_matrix: {
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  };
}

export interface CvFoldMetricsSummary {
  n_folds: number;
  accuracy_mean: number;
  accuracy_std: number;
  precision_mean: number;
  precision_std: number;
  recall_mean: number;
  recall_std: number;
  positive_f1_mean: number;
  positive_f1_std: number;
  macro_f1_mean: number;
  macro_f1_std: number;
  roc_auc_mean: number;
  roc_auc_std: number;
  pr_auc_mean: number;
  pr_auc_std: number;
  brier_score_mean: number;
  brier_score_std: number;
}

export interface GlobalShapImportanceItem {
  feature: string;
  mean_abs_shap: number;
  mean_signed_shap: number;
  unit: string;
  description: string;
}

export interface BleachingRiskEvaluationResponse {
  modelId: string;
  status: 'experimental';
  liveIntegrationAllowed: boolean;
  liveIntegrationGate: {
    live_integration_allowed: boolean;
    status: string;
    reason: string;
  };
  datasetProvenance: {
    source_url: string;
    landing_url: string;
    doi: string;
    license: string;
    accessed_at_utc: string;
    bytes: number;
    sha256: string;
  };
  datasetSummary: {
    deduplicated_events: number;
    unique_sites: number;
    positive_events_gte_10pct: number;
    positive_rate_pct: number;
  };
  splitMethodology: {
    deduplication: string;
    proxy_exclusion: string;
    site_grouped: string;
    chronological: string;
  };
  siteGroupedEvaluation: {
    group_kfold_5: Record<string, CvFoldMetricsSummary>;
    site_holdout_80_20: {
      train_events: number;
      val_events: number;
      test_events: number;
      train_sites: number;
      val_sites: number;
      test_sites: number;
      site_overlap_count: number;
      scale_pos_weight: number;
      best_iteration: number;
      metrics: Record<string, ClassificationMetrics>;
    };
  };
  chronologicalEvaluation: {
    split_dates: {
      train_range: string;
      val_range: string;
      test_range: string;
      train_events: number;
      val_events: number;
      test_all_events: number;
      test_site_disjoint_events: number;
      overlapping_sites_in_test_all: number;
      scale_pos_weight: number;
      best_iteration: number;
    };
    test_all_2016_2020: Record<string, ClassificationMetrics>;
    test_site_disjoint_2016_2020: Record<string, ClassificationMetrics>;
  };
  shapVerification: {
    base_value: number;
    reload_probability_max_diff: number;
    max_additivity_error: number;
    mean_additivity_error: number;
    global_importance: GlobalShapImportanceItem[];
    plots: Record<string, string>;
    heldout_sample_count: number;
  };
  featureSchema: FeatureMetadataItem[];
  heldoutSamples: HeldoutSamplePreview[];
  plotUrls: Record<string, string>;
  warnings: string[];
  disclaimer: string;
}

export interface ShapFeatureContribution {
  feature: string;
  value: number | null;
  shapValue: number;
  absShapValue: number;
  direction: 'increases_risk' | 'decreases_risk' | 'neutral';
  unit: string;
  description: string;
}

export interface BleachingRiskExplainRequest {
  sampleId?: string | null;
  features?: Record<string, number | null> | null;
}

export interface BleachingRiskExplainResponse {
  modelId: string;
  modelFormat: string;
  modelSha256: string;
  taskName: string;
  sampleId?: string | null;
  observedPercentBleaching?: number | null;
  observedLabel?: number | null;
  predictedProbability: number;
  predictedLabel: number;
  decisionThreshold: number;
  rawMargin: number;
  shapBaseValue: number;
  shapSum: number;
  additivityError: number;
  contributions: ShapFeatureContribution[];
  missingFeatures: string[];
  warnings: string[];
  disclaimer: string;
}

async function requestBleachingJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await authFetch(buildApiUrl(path), init);
  if (!res.ok) {
    throw await parseApiError(res);
  }
  return (await res.json()) as T;
}

export function fetchBleachingEvaluation(
  signal?: AbortSignal,
): Promise<BleachingRiskEvaluationResponse> {
  return requestBleachingJson<BleachingRiskEvaluationResponse>(
    '/api/v1/research/bleaching-risk/evaluation',
    { signal },
  );
}

export function explainBleachingRisk(
  payload: BleachingRiskExplainRequest,
  signal?: AbortSignal,
): Promise<BleachingRiskExplainResponse> {
  return requestBleachingJson<BleachingRiskExplainResponse>(
    '/api/v1/research/bleaching-risk/explain',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    },
  );
}
