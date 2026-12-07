import { authFetch, buildApiUrl, parseApiError } from './api';
import type { ClassificationMetrics, CvFoldMetricsSummary } from './v03_bleaching';

export interface NoaaFeatureMetadataItem {
  name: string;
  unit: string;
  description: string;
}

export interface NoaaPresetLocation {
  id: string;
  label: string;
  latitudeDeg: number;
  longitudeDeg: number;
  regionNote: string;
}

export interface NoaaShapContribution {
  feature: string;
  value: number | null;
  shapValue: number;
  absShapValue: number;
  direction: 'increases_risk' | 'decreases_risk' | 'neutral';
  unit: string;
  description: string;
}

export interface NoaaCrwInputProvenance {
  erddapDatasetIds: string[];
  erddapServer: string;
  matchedGridLat: number;
  matchedGridLon: number;
  gridDistanceKm: number;
  assessmentDate: string;
  fetchedAt: string;
  cacheHit: boolean;
  historyDaysUsed: number;
  validDays84d: number;
}

export interface NoaaBleachingModelInfoResponse {
  modelId: string;
  modelFormat: string;
  modelSha256: string;
  taskName: string;
  status: 'ready' | 'unavailable' | 'disabled';
  decisionThreshold: number;
  datasetProvenance: Record<string, unknown>;
  featureSchema: NoaaFeatureMetadataItem[];
  siteGroupedEvaluation: {
    group_kfold_5?: Record<string, CvFoldMetricsSummary>;
    site_holdout_80_20?: {
      train_events: number;
      val_events: number;
      test_events: number;
      train_sites: number;
      val_sites: number;
      test_sites: number;
      site_overlap_count: number;
      metrics: Record<string, ClassificationMetrics>;
    };
  };
  chronologicalEvaluation: {
    split_dates?: {
      train_range: string;
      val_range: string;
      test_range: string;
      train_events: number;
      val_events: number;
      test_all_events: number;
      test_site_disjoint_events: number;
    };
    test_all_ge_2016?: Record<string, ClassificationMetrics>;
    test_site_disjoint_ge_2016?: Record<string, ClassificationMetrics>;
  };
  indianRegionEvaluation: {
    bbox?: { lat_min: number; lat_max: number; lon_min: number; lon_max: number };
    total_indian_region_matched_events?: number;
    total_indian_region_unique_sites?: number;
    total_indian_region_positive_events?: number;
    india_country_only_events?: number;
    global_holdout_evaluated_on_unseen_indian_sites?: {
      n_events: number;
      n_sites: number;
      n_positive: number;
      logistic_regression?: ClassificationMetrics;
      xgboost_balanced?: ClassificationMetrics;
      xgboost_unweighted?: ClassificationMetrics;
    };
    indian_region_5fold_group_cv?: {
      n_events: number;
      n_sites: number;
      n_positive: number;
      majority_dummy?: CvFoldMetricsSummary;
      logistic_regression?: CvFoldMetricsSummary;
      xgboost_balanced?: CvFoldMetricsSummary;
    };
    caveat?: string;
  };
  matchingAuditSummary: Record<string, unknown>;
  lstmFeasibilityVerdict: {
    empirical_verdict?: {
      integrate_bleaching_lstm?: boolean;
      decision?: string;
      reasons?: string[];
    };
    longitudinal_survey_density_audit?: {
      global_deduplicated_events?: number;
      global_unique_sites?: number;
      single_visit_sites_pct?: number;
      repeat_gap_days_median?: number;
    };
    lead_time_crw_forecasting_experiments?: Record<
      string,
      {
        horizon_days?: number;
        n_test?: number;
        xgboost_at_t_minus_h?: { roc_auc?: number; pr_auc?: number; macro_f1?: number };
        lstm_60d_sequence_at_t_minus_h?: {
          roc_auc?: number;
          pr_auc?: number;
          macro_f1?: number;
        };
        logistic_regression_at_t_minus_h?: {
          roc_auc?: number;
          pr_auc?: number;
          macro_f1?: number;
        };
      }
    >;
  };
  presetLocations: NoaaPresetLocation[];
  limitations: string[];
  disclaimer: string;
}

export interface NoaaBleachingAssessRequest {
  latitudeDeg: number;
  longitudeDeg: number;
  assessmentDate?: string | null;
  useCache?: boolean;
}

export interface NoaaBleachingAssessResponse {
  modelId: string;
  modelFormat: string;
  modelSha256: string;
  taskName: string;
  predictedProbability: number;
  predictedLabel: number;
  decisionThreshold: number;
  riskCategory: 'low' | 'moderate' | 'high';
  rawMargin: number;
  shapBaseValue: number;
  shapSum: number;
  additivityError: number;
  contributions: NoaaShapContribution[];
  computedFeatures: Record<string, number>;
  inputProvenance: NoaaCrwInputProvenance;
  warnings: string[];
  limitations: string[];
  disclaimer: string;
}

async function requestNoaaBleachingJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await authFetch(buildApiUrl(path), init);
  if (!res.ok) {
    throw await parseApiError(res);
  }
  return (await res.json()) as T;
}

export function fetchNoaaBleachingModelInfo(
  signal?: AbortSignal,
): Promise<NoaaBleachingModelInfoResponse> {
  return requestNoaaBleachingJson<NoaaBleachingModelInfoResponse>(
    '/api/v1/bleaching-risk/noaa/model-info',
    { signal },
  );
}

export function assessNoaaBleachingRisk(
  payload: NoaaBleachingAssessRequest,
  signal?: AbortSignal,
): Promise<NoaaBleachingAssessResponse> {
  return requestNoaaBleachingJson<NoaaBleachingAssessResponse>(
    '/api/v1/bleaching-risk/noaa/assess',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    },
  );
}
