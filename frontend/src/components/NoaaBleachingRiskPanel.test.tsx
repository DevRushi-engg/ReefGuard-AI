import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '../lib/api';
import type { ClassificationMetrics, CvFoldMetricsSummary } from '../lib/v03_bleaching';
import * as noaaApi from '../lib/v03_bleaching_noaa';
import type {
  NoaaBleachingAssessResponse,
  NoaaBleachingModelInfoResponse,
} from '../lib/v03_bleaching_noaa';
import { NoaaBleachingRiskPanel } from './NoaaBleachingRiskPanel';

vi.mock('../lib/v03_bleaching_noaa', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/v03_bleaching_noaa')>();
  return {
    ...actual,
    fetchNoaaBleachingModelInfo: vi.fn(),
    assessNoaaBleachingRisk: vi.fn(),
  };
});

function makeMetrics(overrides: Partial<ClassificationMetrics> = {}): ClassificationMetrics {
  return {
    n_samples: 1217,
    n_positive: 508,
    positive_rate: 0.4174,
    accuracy: 0.8102,
    precision: 0.7505,
    recall: 0.8169,
    positive_f1: 0.7823,
    macro_f1: 0.807,
    roc_auc: 0.8929,
    pr_auc: 0.8549,
    brier_score: 0.133,
    confusion_matrix: { tn: 571, fp: 138, fn: 93, tp: 415 },
    ...overrides,
  };
}

function makeCvMetrics(overrides: Partial<CvFoldMetricsSummary> = {}): CvFoldMetricsSummary {
  return {
    n_folds: 5,
    accuracy_mean: 0.8088,
    accuracy_std: 0.0068,
    precision_mean: 0.7603,
    precision_std: 0.0167,
    recall_mean: 0.8164,
    recall_std: 0.0213,
    positive_f1_mean: 0.787,
    positive_f1_std: 0.0094,
    macro_f1_mean: 0.8067,
    macro_f1_std: 0.007,
    roc_auc_mean: 0.8949,
    roc_auc_std: 0.0038,
    pr_auc_mean: 0.866,
    pr_auc_std: 0.007,
    brier_score_mean: 0.1317,
    brier_score_std: 0.0029,
    ...overrides,
  };
}

const MOCK_MODEL_INFO: NoaaBleachingModelInfoResponse = {
  modelId: 'reefguard-xgb-noaa-crw-v31',
  modelFormat: 'ubj',
  modelSha256: '86b41010c65bf0b02b7c38b349273b6104fe448d45de09a562e0d5ada3c238ac',
  taskName: 'moderate_to_severe_bleaching_gte_10pct',
  status: 'ready',
  decisionThreshold: 0.5,
  datasetProvenance: {
    labels: 'BCO-DMO 773466 v2 (CC-BY-4.0)',
    environmental: 'NOAA Coral Reef Watch v3.1 Daily 5 km Global',
  },
  featureSchema: [
    {
      name: 'dhw_c_weeks',
      unit: 'deg_C-weeks',
      description: 'NOAA CRW v3.1 5 km Degree Heating Weeks accumulated over trailing 12 weeks',
    },
    {
      name: 'ssta_mean_30d',
      unit: 'deg_C',
      description: '30-day backward mean SST anomaly ([t-29d .. t])',
    },
  ],
  siteGroupedEvaluation: {
    group_kfold_5: {
      majority_dummy: makeCvMetrics({
        accuracy_mean: 0.5669,
        macro_f1_mean: 0.3618,
        positive_f1_mean: 0.0,
        roc_auc_mean: 0.5,
        roc_auc_std: 0.0,
        pr_auc_mean: 0.4331,
        brier_score_mean: 0.4331,
      }),
      logistic_regression: makeCvMetrics({
        accuracy_mean: 0.7667,
        macro_f1_mean: 0.7643,
        positive_f1_mean: 0.7408,
        roc_auc_mean: 0.8372,
        roc_auc_std: 0.0072,
        pr_auc_mean: 0.7814,
        brier_score_mean: 0.1651,
      }),
      xgboost_balanced: makeCvMetrics(),
    },
    site_holdout_80_20: {
      train_events: 4061,
      val_events: 709,
      test_events: 1217,
      train_sites: 3190,
      val_sites: 563,
      test_sites: 939,
      site_overlap_count: 0,
      metrics: {
        majority_dummy: makeMetrics({
          accuracy: 0.5826,
          macro_f1: 0.3681,
          positive_f1: 0.0,
          roc_auc: 0.5,
          pr_auc: 0.4174,
          brier_score: 0.4174,
        }),
        logistic_regression: makeMetrics({
          accuracy: 0.7601,
          macro_f1: 0.7564,
          positive_f1: 0.7266,
          roc_auc: 0.8259,
          pr_auc: 0.7612,
          brier_score: 0.1705,
        }),
        xgboost_balanced: makeMetrics(),
      },
    },
  },
  chronologicalEvaluation: {
    split_dates: {
      train_range: '1998-01-15 .. 2013-11-02',
      val_range: '2014-03-05 .. 2015-12-20',
      test_range: '2016-01-07 .. 2019-12-20',
      train_events: 3940,
      val_events: 834,
      test_all_events: 1213,
      test_site_disjoint_events: 578,
    },
    test_site_disjoint_ge_2016: {
      majority_dummy: makeMetrics({ roc_auc: 0.5, pr_auc: 0.3651 }),
      logistic_regression: makeMetrics({ roc_auc: 0.7954, pr_auc: 0.7423 }),
      xgboost_balanced: makeMetrics({ roc_auc: 0.81, pr_auc: 0.7591 }),
    },
  },
  indianRegionEvaluation: {
    total_indian_region_matched_events: 188,
    total_indian_region_unique_sites: 139,
    total_indian_region_positive_events: 74,
    global_holdout_evaluated_on_unseen_indian_sites: {
      n_events: 30,
      n_sites: 29,
      n_positive: 18,
      logistic_regression: makeMetrics({
        n_samples: 30,
        n_positive: 18,
        accuracy: 0.6,
        macro_f1: 0.5833,
        positive_f1: 0.5,
        roc_auc: 0.7361,
        pr_auc: 0.868,
        brier_score: 0.2663,
      }),
      xgboost_balanced: makeMetrics({
        n_samples: 30,
        n_positive: 18,
        accuracy: 0.8,
        macro_f1: 0.8,
        positive_f1: 0.8,
        roc_auc: 0.8981,
        pr_auc: 0.948,
        brier_score: 0.1774,
      }),
    },
    indian_region_5fold_group_cv: {
      n_events: 188,
      n_sites: 139,
      n_positive: 74,
      majority_dummy: makeCvMetrics({ accuracy_mean: 0.607, roc_auc_mean: 0.5, roc_auc_std: 0 }),
      logistic_regression: makeCvMetrics({
        accuracy_mean: 0.9252,
        roc_auc_mean: 0.9683,
        roc_auc_std: 0.0226,
      }),
      xgboost_balanced: makeCvMetrics({
        accuracy_mean: 0.9253,
        roc_auc_mean: 0.9622,
        roc_auc_std: 0.0227,
      }),
    },
    caveat:
      'Indian-region subset (65..95E, 4..25N: Maldives, India, Sri Lanka, Bangladesh) has modest sample size (<200 events); per-fold and holdout metrics carry wide sampling variance.',
  },
  matchingAuditSummary: {
    matched_valid_events: 5987,
  },
  lstmFeasibilityVerdict: {
    empirical_verdict: {
      integrate_bleaching_lstm: false,
      decision: 'DO_NOT_INTEGRATE_LSTM_BLEACHING_FORECAST',
      reasons: [
        '81.72% of BCO-DMO 773466 sites have only a single recorded survey, preventing genuine autoregressive bleaching-trajectory forecasting.',
        'Without future SST/weather inputs, lead-time CRW-only forecasting (+7d/+14d/+30d) loses acute heat-stress signal.',
      ],
    },
    longitudinal_survey_density_audit: {
      global_deduplicated_events: 17368,
      global_unique_sites: 11068,
      single_visit_sites_pct: 81.72,
      repeat_gap_days_median: 350,
    },
    lead_time_crw_forecasting_experiments: {
      lead_7d: {
        horizon_days: 7,
        n_test: 1217,
        xgboost_at_t_minus_h: { roc_auc: 0.911, pr_auc: 0.8755, macro_f1: 0.8354 },
        lstm_60d_sequence_at_t_minus_h: { roc_auc: 0.8791, pr_auc: 0.8296, macro_f1: 0.7839 },
      },
      lead_14d: {
        horizon_days: 14,
        n_test: 1217,
        xgboost_at_t_minus_h: { roc_auc: 0.9145, pr_auc: 0.8796, macro_f1: 0.835 },
        lstm_60d_sequence_at_t_minus_h: { roc_auc: 0.8805, pr_auc: 0.8336, macro_f1: 0.7965 },
      },
      lead_30d: {
        horizon_days: 30,
        n_test: 1217,
        xgboost_at_t_minus_h: { roc_auc: 0.9092, pr_auc: 0.8695, macro_f1: 0.8263 },
        lstm_60d_sequence_at_t_minus_h: { roc_auc: 0.8739, pr_auc: 0.8216, macro_f1: 0.7779 },
      },
    },
  },
  presetLocations: [
    {
      id: 'lakshadweep',
      label: 'Lakshadweep, India',
      latitudeDeg: 10.325,
      longitudeDeg: 72.875,
      regionNote: 'Arabian Sea atolls · NOAA CRW 5 km monitoring area',
    },
    {
      id: 'gulf_of_kutch',
      label: 'Gulf of Kutch, India',
      latitudeDeg: 22.225,
      longitudeDeg: 69.575,
      regionNote: 'North-west India coastal reefs · NOAA CRW 5 km monitoring area',
    },
    {
      id: 'gulf_of_mannar',
      label: 'Gulf of Mannar, India',
      latitudeDeg: 8.85,
      longitudeDeg: 78.975,
      regionNote: 'South-east India biosphere reserve · NOAA CRW 5 km monitoring area',
    },
  ],
  limitations: [
    'Trained on BCO-DMO 773466 bleaching observations paired with 5 km NOAA CRW v3.1 satellite SST/HotSpot/DHW grid cells; satellite 5 km skin temperature is not an in-situ colony logger.',
    'scale_pos_weight probabilities prioritize bleaching recall and are not calibrated clinical/ecological certainty.',
  ],
  disclaimer:
    'Experimental NOAA CRW v3.1 5 km satellite decision-support model; outputs are model scores, not calibrated ecological certainty.',
};

const MOCK_ASSESS_RESPONSE: NoaaBleachingAssessResponse = {
  modelId: 'reefguard-xgb-noaa-crw-v31',
  modelFormat: 'ubj',
  modelSha256: '86b41010c65bf0b02b7c38b349273b6104fe448d45de09a562e0d5ada3c238ac',
  taskName: 'moderate_to_severe_bleaching_gte_10pct',
  predictedProbability: 0.784,
  predictedLabel: 1,
  decisionThreshold: 0.5,
  riskCategory: 'high',
  rawMargin: 1.289,
  shapBaseValue: 0.012,
  shapSum: 1.277,
  additivityError: 1.25e-6,
  contributions: [
    {
      feature: 'dhw_c_weeks',
      value: 4.65,
      shapValue: 0.742,
      absShapValue: 0.742,
      direction: 'increases_risk',
      unit: 'deg_C-weeks',
      description: 'NOAA CRW v3.1 5 km Degree Heating Weeks accumulated over trailing 12 weeks',
    },
    {
      feature: 'ssta_mean_30d',
      value: 1.41,
      shapValue: 0.385,
      absShapValue: 0.385,
      direction: 'increases_risk',
      unit: 'deg_C',
      description: '30-day backward mean SST anomaly ([t-29d .. t])',
    },
    {
      feature: 'latitude_deg',
      value: 10.325,
      shapValue: -0.115,
      absShapValue: 0.115,
      direction: 'decreases_risk',
      unit: 'deg_N',
      description: 'Site / query latitude in decimal degrees',
    },
  ],
  computedFeatures: {
    sst_c: 31.12,
    ssta_c: 1.38,
    hotspot_c: 1.24,
    dhw_c_weeks: 4.65,
    dhw_max_84d: 4.65,
  },
  inputProvenance: {
    erddapDatasetIds: ['dhw_5km'],
    erddapServer: 'https://pae-paha.pacioos.hawaii.edu/erddap',
    matchedGridLat: 10.325,
    matchedGridLon: 72.875,
    gridDistanceKm: 0.0,
    assessmentDate: '2026-12-03',
    fetchedAt: '2026-12-07T04:00:00Z',
    cacheHit: false,
    historyDaysUsed: 90,
    validDays84d: 84,
  },
  warnings: [
    'Predicted probability uses scale_pos_weight recall balancing on historical BCO-DMO 773466 events and is not calibrated ecological certainty.',
  ],
  limitations: MOCK_MODEL_INFO.limitations,
  disclaimer: MOCK_MODEL_INFO.disclaimer,
};

describe('NoaaBleachingRiskPanel', () => {
  beforeEach(() => {
    vi.resetAllMocks();
    vi.mocked(noaaApi.fetchNoaaBleachingModelInfo).mockResolvedValue(MOCK_MODEL_INFO);
  });

  it('renders nothing when disabled', () => {
    const { container } = render(<NoaaBleachingRiskPanel enabled={false} />);
    expect(container.firstChild).toBeNull();
    expect(noaaApi.fetchNoaaBleachingModelInfo).not.toHaveBeenCalled();
  });

  it('renders Indian preset buttons, global & Indian-region benchmarks with caveat, and LSTM non-integration disclosure', async () => {
    const user = userEvent.setup();
    render(<NoaaBleachingRiskPanel enabled={true} />);

    await waitFor(() => {
      expect(
        screen.getByText(/Operational NOAA CRW v3\.1 Bleaching Risk \(XGBoost \+ TreeExplainer SHAP\)/i),
      ).toBeInTheDocument();
    });

    // Indian preset buttons
    const lakshadweepBtn = screen.getByRole('button', { name: 'Lakshadweep, India' });
    const kutchBtn = screen.getByRole('button', { name: 'Gulf of Kutch, India' });
    const mannarBtn = screen.getByRole('button', { name: 'Gulf of Mannar, India' });
    expect(lakshadweepBtn).toBeInTheDocument();
    expect(kutchBtn).toBeInTheDocument();
    expect(mannarBtn).toBeInTheDocument();

    // Selecting Gulf of Kutch updates coordinate inputs
    await user.click(kutchBtn);
    expect(screen.getByLabelText('Latitude (degrees)')).toHaveValue('22.225');
    expect(screen.getByLabelText('Longitude (degrees)')).toHaveValue('69.575');

    // Global holdout metrics rendered initially
    expect(screen.getByText('XGBoost Balanced (Operational Model)')).toBeInTheDocument();
    expect(screen.getByText('0.893')).toBeInTheDocument();

    // Switch to Indian Unseen Holdout tab and verify Indian-region subset metrics & caveat
    await user.click(screen.getByRole('button', { name: /Indian Unseen Holdout \(n=30\)/i }));
    expect(
      screen.getByText('XGBoost Balanced (Global Model on Unseen Indian Sites)'),
    ).toBeInTheDocument();
    expect(screen.getByText('0.898')).toBeInTheDocument();
    expect(screen.getByText(/Indian-Region Small-Sample Caveat:/i)).toBeInTheDocument();
    expect(screen.getByText(/modest sample size \(<200 events\)/i)).toBeInTheDocument();

    // Switch to Indian 5-Fold CV tab
    await user.click(screen.getByRole('button', { name: /Indian 5-Fold CV \(n=188\)/i }));
    expect(screen.getByText('XGBoost Balanced (Indian 5-Fold Site CV)')).toBeInTheDocument();
    expect(screen.getByText(/0\.962 ± 0\.023/)).toBeInTheDocument();

    // Honest LSTM non-integration disclosure
    expect(
      screen.getByText('DO_NOT_INTEGRATE_LSTM_BLEACHING_FORECAST'),
    ).toBeInTheDocument();
    expect(screen.getByText(/11,068/)).toBeInTheDocument();
    expect(screen.getAllByText(/81\.72%/).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText(/\+7d Lead \(n=1217\)/i)).toBeInTheDocument();
  });

  it('runs operational assessment and displays predicted probability, SHAP contributions, ERDDAP provenance, and limitations', async () => {
    vi.mocked(noaaApi.assessNoaaBleachingRisk).mockResolvedValue(MOCK_ASSESS_RESPONSE);
    const user = userEvent.setup();

    render(<NoaaBleachingRiskPanel enabled={true} />);

    await waitFor(() => {
      expect(
        screen.getByRole('button', { name: /Run Operational Assessment/i }),
      ).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /Run Operational Assessment/i }));

    await waitFor(() => {
      expect(noaaApi.assessNoaaBleachingRisk).toHaveBeenCalledTimes(1);
      expect(screen.getByText('78.4%')).toBeInTheDocument();
    });

    // Risk category & SHAP summary metrics
    expect(screen.getByText(/high risk · Label 1/i)).toBeInTheDocument();
    expect(screen.getAllByText('1.289')).toHaveLength(2);

    // SHAP feature contributions
    expect(screen.getByText('dhw_c_weeks')).toBeInTheDocument();
    expect(screen.getByText('+0.742')).toBeInTheDocument();
    expect(screen.getByText('ssta_mean_30d')).toBeInTheDocument();
    expect(screen.getByText('+0.385')).toBeInTheDocument();
    expect(screen.getByText('latitude_deg')).toBeInTheDocument();
    expect(screen.getByText('-0.115')).toBeInTheDocument();

    // ERDDAP grid provenance
    expect(screen.getByText(/ERDDAP Grid Input Provenance/i)).toBeInTheDocument();
    expect(
      screen.getByText('https://pae-paha.pacioos.hawaii.edu/erddap'),
    ).toBeInTheDocument();
    expect(screen.getByText('dhw_5km')).toBeInTheDocument();
    expect(screen.getByText(/90\/90d \(84d: 84\/84\) · live ERDDAP/i)).toBeInTheDocument();
    expect(screen.getByText('Assessment Date:')).toBeInTheDocument();
    expect(screen.getByText('2026-12-03')).toBeInTheDocument();
    expect(screen.getByText('Fetched At (UTC):')).toBeInTheDocument();
    expect(screen.getByText('2026-12-07T04:00:00Z')).toBeInTheDocument();
    expect(screen.getByText('Model Version / SHA-256:')).toBeInTheDocument();
    const modelShaNode = screen.getByText('reefguard-xgb-noaa-crw-v31 (86b41010c65b…)');
    expect(modelShaNode).toBeInTheDocument();
    expect(modelShaNode).toHaveAttribute(
      'title',
      '86b41010c65bf0b02b7c38b349273b6104fe448d45de09a562e0d5ada3c238ac',
    );

    // Limitations & disclaimer
    expect(screen.getByText(/not an in-situ colony logger/i)).toBeInTheDocument();
    expect(
      screen.getAllByText(/not calibrated ecological certainty/i).length,
    ).toBeGreaterThanOrEqual(2);
  });

  it('renders error alert on 422 NO_OCEAN_PIXEL_DATA without fabricating prediction numbers', async () => {
    vi.mocked(noaaApi.assessNoaaBleachingRisk).mockRejectedValue(
      new ApiError({
        status: 422,
        code: 'NO_OCEAN_PIXEL_DATA',
        message: 'No valid ocean pixel data on 2026-12-03 near (10.3250, 72.8750).',
        field: 'latitudeDeg',
        requestId: 'req-no-ocean-422',
      }),
    );

    const user = userEvent.setup();
    render(<NoaaBleachingRiskPanel enabled={true} />);

    await waitFor(() => {
      expect(
        screen.getByRole('button', { name: /Run Operational Assessment/i }),
      ).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /Run Operational Assessment/i }));

    await waitFor(() => {
      const alert = screen.getByRole('alert');
      expect(alert).toBeInTheDocument();
      expect(alert).toHaveTextContent('NOAA CRW Grid Assessment Rejected / Unavailable');
      expect(alert).toHaveTextContent('NO_OCEAN_PIXEL_DATA');
      expect(alert).toHaveTextContent('No valid ocean pixel data on 2026-12-03');
    });

    // Must not fabricate prediction numbers or SHAP values
    expect(screen.queryByText(/Predicted Prob/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Raw Margin/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Additivity Err/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/ERDDAP Grid Input Provenance/i)).not.toBeInTheDocument();
  });
});
