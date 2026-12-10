import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { SurveyResultView } from '../components/SurveyResultView';
import { AppProvider } from '../context/AppContext';
import { AuthProvider } from '../context/AuthContext';
import * as api from '../lib/api';
import * as bleachingApi from '../lib/v03_bleaching';
import * as forecastApi from '../lib/v03_forecast';
import * as visionV03Api from '../lib/v03_vision';
import { AboutPage } from '../pages/AboutPage';
import { ClimatePage } from '../pages/ClimatePage';
import { NewSurveyPage } from '../pages/NewSurveyPage';
import { ResearchPage } from '../pages/ResearchPage';
import { TEST_RESEARCHER_SESSION } from '../test/authHelpers';
import type { CapabilitiesResponse, HealthResponse, SurveyRecord } from '../types/api';

vi.mock('../lib/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/api')>();
  return {
    ...actual,
    fetchHealth: vi.fn(),
    fetchCapabilities: vi.fn(),
    fetchRegions: vi.fn(),
    fetchRegionClimate: vi.fn(),
    getOutlook: vi.fn(),
    uploadImage: vi.fn(),
    segmentUpload: vi.fn(),
    createSurvey: vi.fn(),
    downloadSurveyReportPdf: vi.fn(),
  };
});

vi.mock('../lib/v03_vision', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/v03_vision')>();
  return {
    ...actual,
    preprocessUpload: vi.fn(),
    segmentUploadSam2: vi.fn(),
  };
});

vi.mock('../lib/v03_forecast', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/v03_forecast')>();
  return {
    ...actual,
    fetchRegionSstForecast: vi.fn(),
  };
});

vi.mock('../lib/v03_bleaching', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/v03_bleaching')>();
  return {
    ...actual,
    fetchBleachingEvaluation: vi.fn(),
    explainBleachingRisk: vi.fn(),
  };
});

const MOCK_CAPS: CapabilitiesResponse['capabilities'] = {
  bleaching_classifier: {
    id: 'bleaching_classifier',
    label: 'M1 Hard-Coral Bleaching Classifier (ViT)',
    category: 'Production / Baseline Retained (Pretrained Verified)',
    status: 'ready',
    enabled: true,
    liveIntegrated: true,
    modelId: 'NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1',
    revision: '678da240bd46d5a00d5d0f26cd5e4e129685ca71',
    license: 'agpl-3.0',
    disclaimer: 'Closed-set binary classifier.',
    errorCode: null,
  },
  semantic_segmentation: {
    id: 'semantic_segmentation',
    label: 'M3 Semantic Coral Segmentation (SegFormer-B2 Coralscapes)',
    category: 'Production / Baseline Retained (Pretrained Verified)',
    status: 'ready',
    enabled: true,
    liveIntegrated: true,
    modelId: 'EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024',
    revision: 'c4bf10da31d01e6d628da7febec9dc52f8c708e4',
    license: 'apache-2.0',
    disclaimer: 'Experimental semantic segmentation.',
    errorCode: null,
  },
  underwater_preprocessing: {
    id: 'underwater_preprocessing',
    label: 'OpenCV Underwater Visual Preprocessing',
    category: 'Integrated — Pretrained / Deterministic Pipeline',
    status: 'ready',
    enabled: true,
    liveIntegrated: true,
    modelId: 'opencv-lab-clahe-wb-v1',
    revision: '5.1.0',
    license: 'apache-2.0',
    disclaimer: 'Visual inspection enhancement only; appliedToClassifier=false.',
    errorCode: null,
  },
  sam2_segmentation: {
    id: 'sam2_segmentation',
    label: 'SAM2.1 Hiera Tiny Promptable Segmentation',
    category: 'Integrated — Pretrained / Deterministic Pipeline',
    status: 'ready',
    enabled: true,
    liveIntegrated: true,
    modelId: 'facebook/sam2.1-hiera-tiny',
    revision: 'de431c4043854a71d8101e17995dfe596bf101a5',
    license: 'apache-2.0',
    disclaimer: 'Promptable binary foreground mask.',
    errorCode: null,
  },
  sst_forecast: {
    id: 'sst_forecast',
    label: 'PyTorch LSTM Experimental SST Forecasting',
    category: 'Integrated — Custom Trained & Validated',
    status: 'ready',
    enabled: true,
    liveIntegrated: true,
    modelId: 'reefguard-lstm-sst-v03',
    revision: null,
    license: 'agpl-3.0',
    disclaimer: 'Experimental regional SST trajectory only.',
    errorCode: null,
  },
  bleaching_risk_xgboost: {
    id: 'bleaching_risk_xgboost',
    label: 'XGBoost Bleaching Model + TreeExplainer SHAP (Research)',
    category: 'Experimental / Research-Only (Gated — Not Live Integrated)',
    status: 'experimental',
    enabled: true,
    liveIntegrated: false,
    modelId: 'reefguard-xgb-bcodmo-773466',
    revision: null,
    license: 'agpl-3.0',
    disclaimer: 'Research evaluation module trained on BCO-DMO 773466.',
    errorCode: null,
  },
  coral_detection: {
    id: 'coral_detection',
    label: 'YOLO11 Coral Region Detection',
    category: 'Experimental / Research-Only (Gated — Not Live Integrated)',
    status: 'disabled',
    enabled: false,
    liveIntegrated: false,
    modelId: null,
    revision: null,
    license: null,
    disclaimer: 'Gated out of live UI after sequence-grouped evaluation.',
    errorCode: 'CORAL_DETECTION_DISABLED',
  },
  species_taxonomy: {
    id: 'species_taxonomy',
    label: 'EfficientNetV2-S Coral Morphology Taxonomy (4-Class)',
    category: 'Integrated — Custom Trained & Validated',
    status: 'ready',
    enabled: true,
    liveIntegrated: true,
    modelId: 'reefguard-efficientnetv2s-coral-morphology',
    revision: 'ce6fa7f56460e1a8f683e4d73b2858145cf70020',
    license: 'Apache-2.0',
    disclaimer: 'Morphology-level classifier on confirmed hard-coral ROIs.',
    errorCode: null,
  },
  vit_xai: {
    id: 'vit_xai',
    label: 'ViT Visual Explainability (Gradient-Weighted Attention Rollout)',
    category: 'Integrated — Pretrained / Deterministic Pipeline',
    status: 'ready',
    enabled: true,
    liveIntegrated: true,
    modelId: 'NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1',
    revision: '678da240bd46d5a00d5d0f26cd5e4e129685ca71',
    license: 'agpl-3.0',
    disclaimer: 'Class-conditional 14x14 ViT attention rollout.',
    errorCode: null,
  },
  copernicus_marine: {
    id: 'copernicus_marine',
    label: 'Copernicus Marine Service Integration',
    category: 'Blocked / Deferred (Data, Compute, License, or API Constraint)',
    status: 'blocked',
    enabled: false,
    liveIntegrated: false,
    modelId: 'GLOBAL_ANALYSISFORECAST_PHY_001_024',
    revision: null,
    license: 'Copernicus Marine Service License',
    disclaimer: 'Blocked pending credentials.',
    errorCode: 'CREDENTIALS_REQUIRED',
  },
};

const MOCK_HEALTH: HealthResponse = {
  status: 'ok',
  db: { status: 'ok', latencyMs: 1.2 },
  model: {
    status: 'ready',
    modelId: 'NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1',
    revision: '678da240bd46d5a00d5d0f26cd5e4e129685ca71',
    device: 'cpu',
  },
  segmentation: {
    status: 'ready',
    modelId: 'EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024',
    revision: 'c4bf10da31d01e6d628da7febec9dc52f8c708e4',
    device: 'cpu',
    maxDim: 1024,
    allowlistVersion: 'coralscapes-hard-coral-v1',
  },
  noaaCache: { regionsCached: 3 },
  version: '0.1.0',
  capabilities: MOCK_CAPS,
};

describe('v0.3 Phase 8 Frontend Integration Suite', () => {
  beforeEach(() => {
    vi.resetAllMocks();
    vi.mocked(api.fetchHealth).mockResolvedValue(MOCK_HEALTH);
    vi.mocked(api.fetchCapabilities).mockResolvedValue({
      version: '0.1.0',
      capabilities: MOCK_CAPS,
    });
    vi.mocked(api.fetchRegions).mockResolvedValue({
      regions: [
        {
          id: 'lakshadweep',
          name: 'Lakshadweep, India',
          marker: { lat: 10.325, lon: 72.875 },
          sourceUrl: 'https://www.coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt',
          latestObservationDate: '2026-12-03',
          fetchedAt: '2026-12-06T12:00:00Z',
          status: 'cached',
        },
      ],
    });
  });

  it('NewSurveyPage renders v0.3 preprocessing, SAM2, XAI, morphology controls and omits disabled detector', async () => {
    vi.mocked(api.uploadImage).mockResolvedValue({
      uploadId: '11111111-1111-4111-8111-111111111111',
      width: 512,
      height: 512,
      contentType: 'image/png',
      originalSha256: 'abc123',
      previewUrl: '/api/v1/artifacts/22222222-2222-4222-8222-222222222222',
      expiresAt: '2026-12-07T14:00:00Z',
    });
    vi.mocked(visionV03Api.preprocessUpload).mockResolvedValue({
      preprocessId: '33333333-3333-4333-8333-333333333333',
      uploadId: '11111111-1111-4111-8111-111111111111',
      width: 512,
      height: 512,
      previewUrl: '/api/v1/artifacts/44444444-4444-4444-8444-444444444444',
      config: visionV03Api.DEFAULT_PREPROCESS_CONFIG,
      appliedToClassifier: false,
      elapsedMs: 14.5,
      warnings: [],
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <AuthProvider initialSession={TEST_RESEARCHER_SESSION}>
          <AppProvider>
            <NewSurveyPage />
          </AppProvider>
        </AuthProvider>
      </MemoryRouter>,
    );

    const input = document.getElementById('coral-image-file-input') as HTMLInputElement;
    await user.upload(input, new File([new Uint8Array([1, 2, 3])], 'coral.png', { type: 'image/png' }));

    await waitFor(() => {
      expect(screen.getByText(/Underwater Visual Preprocessing \(OpenCV\)/i)).toBeInTheDocument();
    });

    // Run preprocessing and verify Reset to Original appears
    await user.click(screen.getByRole('button', { name: /Enhance for Inspection/i }));
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /Reset to Original/i })).toBeInTheDocument();
    });

    // Advance to Step 2 -> SAM2, XAI, Morphology appear; disabled YOLO detector does NOT appear
    await user.click(screen.getByRole('button', { name: /Continue to ROI selection/i }));
    expect(screen.getAllByText(/SAM2\.1/i).length).toBeGreaterThan(0);
    expect(screen.getByText(/Generate ViT Visual Explainability \(XAI\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Include 4-Class Coral Morphology \(EfficientNetV2-S\)/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Detect Coral/i })).not.toBeInTheDocument();
  });

  it('ClimatePage renders Experimental LSTM SST Forecast panel alongside external NOAA outlook', async () => {
    vi.mocked(api.fetchRegionClimate).mockResolvedValue({
      stationId: 'lakshadweep',
      stationName: 'Lakshadweep, India',
      sourceUrl: 'https://www.coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt',
      status: 'cached',
      delayed: false,
      rows: [],
      warnings: [],
      parserVersion: 'noaa-crw-v1',
    });
    vi.mocked(api.getOutlook).mockResolvedValue({
      status: 'cached',
      sourceUrl: 'https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/index_all.php',
      productPageUrl: 'https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/index_all.php',
      productName: 'NOAA Coral Reef Watch 4-Month Coral Bleaching Outlook (CFSv2 v5)',
      resolution: '0.5 degree',
      issuedAt: '2026-12-01T15:04:10+00:00',
      validPeriod: 'Dec 2026 - Mar 2027',
      fetchedAt: '2026-12-06T12:00:00+00:00',
      rawSha256: 'abc123',
      disclaimer: 'External NOAA CFSv2 v5 experimental outlook; not a local ReefGuard LSTM forecast.',
      warnings: [],
    });
    vi.mocked(forecastApi.fetchRegionSstForecast).mockResolvedValue({
      regionId: 'lakshadweep',
      stationName: 'Lakshadweep, India',
      status: 'ready',
      experimental: true,
      modelId: 'reefguard-lstm-sst-v03',
      license: 'agpl-3.0',
      lookbackDaysRequired: 60,
      validConsecutiveDays: 60,
      observationDate: '2026-12-03',
      latestSstC: 28.9,
      forecasts: [
        { horizonDays: 7, targetDate: '2026-12-10', predictedSstC: 29.02, deltaFromLatestC: 0.12 },
        { horizonDays: 14, targetDate: '2026-12-17', predictedSstC: 29.15, deltaFromLatestC: 0.25 },
        { horizonDays: 30, targetDate: '2027-01-02', predictedSstC: 29.4, deltaFromLatestC: 0.5 },
      ],
      benchmarks: [
        {
          horizonDays: 7,
          nTestWindows: 2190,
          lstm: { maeC: 0.259, rmseC: 0.341 },
          persistence: { maeC: 0.253, rmseC: 0.33 },
          trainDoyClimatology: { maeC: 0.65, rmseC: 0.8 },
          lstmBeatsPersistence: false,
          lstmBeatsClimatology: true,
        },
      ],
      disclaimer: 'Experimental regional SST trajectory only; not a validated coral bleaching prediction.',
      warnings: [],
    });

    render(
      <MemoryRouter>
        <AuthProvider initialSession={TEST_RESEARCHER_SESSION}>
          <AppProvider>
            <ClimatePage />
          </AppProvider>
        </AuthProvider>
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText(/Experimental SST Trajectory Forecast \(PyTorch LSTM\)/i)).toBeInTheDocument();
      expect(screen.getByText(/29\.02 °C/)).toBeInTheDocument();
      expect(screen.getByText(/Experimental SST Only — Not Bleaching Prediction/i)).toBeInTheDocument();
      expect(screen.getByText(/Official External NOAA 4-Month Outlook/i)).toBeInTheDocument();
    });
  });

  it('ResearchPage renders XGBoost + TreeExplainer SHAP evaluation and gated/blocked disclosures', async () => {
    vi.mocked(bleachingApi.fetchBleachingEvaluation).mockResolvedValue({
      modelId: 'reefguard-xgb-bcodmo-773466',
      status: 'experimental',
      liveIntegrationAllowed: false,
      liveIntegrationGate: {
        live_integration_allowed: false,
        status: 'blocked_missing_site_predictors',
        reason: 'Live NOAA station rows lack benthic predictors.',
      },
      datasetProvenance: {
        source_url: 'https://www.bco-dmo.org/dataset/773466',
        landing_url: 'https://www.bco-dmo.org/dataset/773466',
        doi: '10.26008/1912/bco-dmo.773466.2',
        license: 'CC-BY-4.0',
        accessed_at_utc: '2026-12-06T13:10:00Z',
        bytes: 16772400,
        sha256: '78cc014b',
      },
      datasetSummary: {
        deduplicated_events: 17368,
        unique_sites: 11068,
        positive_events_gte_10pct: 5002,
        positive_rate_pct: 28.8,
      },
      splitMethodology: {
        deduplication: 'Site_ID + Date',
        proxy_exclusion: 'Percent_Bleaching excluded',
        site_grouped: 'GroupKFold 5 + 80/20',
        chronological: '>=2016 test',
      },
      siteGroupedEvaluation: {
        group_kfold_5: {},
        site_holdout_80_20: {
          train_events: 11000,
          val_events: 2897,
          test_events: 3471,
          train_sites: 7000,
          val_sites: 1800,
          test_sites: 2268,
          site_overlap_count: 0,
          scale_pos_weight: 2.5,
          best_iteration: 799,
          metrics: {
            xgboost_balanced: {
              n_samples: 3471,
              n_positive: 1000,
              positive_rate: 0.288,
              accuracy: 0.83,
              precision: 0.72,
              recall: 0.78,
              positive_f1: 0.75,
              macro_f1: 0.807,
              roc_auc: 0.897,
              pr_auc: 0.783,
              brier_score: 0.127,
              confusion_matrix: { tn: 2100, fp: 371, fn: 220, tp: 780 },
            },
          },
        },
      },
      chronologicalEvaluation: {
        split_dates: {
          train_range: '1980-06-15..2013-12-29',
          val_range: '2014-01-01..2015-12-31',
          test_range: '2016-01-01..2020-08-15',
          train_events: 11000,
          val_events: 3597,
          test_all_events: 2771,
          test_site_disjoint_events: 1301,
          overlapping_sites_in_test_all: 1470,
          scale_pos_weight: 2.5,
          best_iteration: 799,
        },
        test_all_2016_2020: {},
        test_site_disjoint_2016_2020: {},
      },
      shapVerification: {
        base_value: 0.0864,
        reload_probability_max_diff: 0.0,
        max_additivity_error: 8.66e-6,
        mean_additivity_error: 1.13e-6,
        global_importance: [
          {
            feature: 'Depth_m',
            mean_abs_shap: 0.5031,
            mean_signed_shap: -0.04,
            unit: 'm',
            description: 'Survey depth',
          },
        ],
        plots: {},
        heldout_sample_count: 1,
      },
      featureSchema: [{ name: 'Depth_m', unit: 'm', description: 'Survey depth' }],
      heldoutSamples: [
        {
          sampleId: 'sample-001',
          siteId: 101,
          date: '2018-05-12',
          oceanName: 'Indian',
          countryName: 'Maldives',
          observedPercentBleaching: 45.0,
          observedLabel: 1,
          features: { Depth_m: 6.5 },
        },
      ],
      plotUrls: {},
      warnings: [],
      disclaimer: 'Research-only evaluation.',
    });

    vi.mocked(bleachingApi.explainBleachingRisk).mockResolvedValue({
      modelId: 'reefguard-xgb-bcodmo-773466',
      modelFormat: 'ubj',
      modelSha256: '418e0e88',
      taskName: 'retrospective_bleaching_gte_10pct',
      sampleId: 'sample-001',
      observedPercentBleaching: 45.0,
      observedLabel: 1,
      predictedProbability: 0.81,
      predictedLabel: 1,
      decisionThreshold: 0.5,
      rawMargin: 1.45,
      shapBaseValue: 0.0864,
      shapSum: 1.3636,
      additivityError: 1.2e-6,
      contributions: [
        {
          feature: 'Depth_m',
          value: 6.5,
          shapValue: 0.42,
          absShapValue: 0.42,
          direction: 'increases_risk',
          unit: 'm',
          description: 'Survey depth',
        },
      ],
      missingFeatures: [],
      warnings: [],
      disclaimer: 'Research-only TreeExplainer explanation.',
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <AuthProvider initialSession={TEST_RESEARCHER_SESSION}>
          <AppProvider>
            <ResearchPage />
          </AppProvider>
        </AuthProvider>
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText(/Research Evaluation & Gated Modules/i)).toBeInTheDocument();
      expect(screen.getByText(/YOLO11 Coral Region Detection/i)).toBeInTheDocument();
      expect(screen.getByText(/blocked \(CREDENTIALS_REQUIRED\)/i)).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /Run XGBoost \+ SHAP/i })).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /Run XGBoost \+ SHAP/i }));
    await waitFor(() => {
      expect(screen.getByText(/81\.0%/)).toBeInTheDocument();
    });
  });

  it('AboutPage renders Live Module Capabilities & 7-Category Registry and AGPL-3.0 disclosures', async () => {
    render(
      <MemoryRouter>
        <AuthProvider initialSession={TEST_RESEARCHER_SESSION}>
          <AppProvider>
            <AboutPage />
          </AppProvider>
        </AuthProvider>
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText(/Live Module Capabilities & 7-Category Registry/i)).toBeInTheDocument();
      expect(screen.getByText(/SAM2\.1 Hiera Tiny Promptable Segmentation/i)).toBeInTheDocument();
      expect(screen.getByText(/GNU Affero General Public License v3\.0/i)).toBeInTheDocument();
      expect(screen.getByText(/No Fused Health Score/i)).toBeInTheDocument();
    });
  });

  it('SurveyResultView renders v0.3 XAI, taxonomy, preprocessing and tolerates NULL v0.2.1 surveys', () => {
    const v03Survey: SurveyRecord = {
      id: 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',
      createdAt: '2026-12-06T12:00:00Z',
      status: 'complete',
      image: {
        uploadId: 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
        width: 512,
        height: 512,
        originalSha256: 'deadbeef',
        previewUrl: '/api/v1/artifacts/11111111-1111-4111-8111-111111111111',
        cropUrl: '/api/v1/artifacts/22222222-2222-4222-8222-222222222222',
      },
      imageOrigin: { provenance: 'unknown' },
      environmentRegionId: 'lakshadweep',
      pairingConfirmed: false,
      pairingStatus: 'unpaired',
      notes: '',
      health: {
        status: 'complete',
        rawLabel: 'CORAL_BL',
        displayLabel: 'Bleached hard coral',
        scores: { CORAL: 0.15, CORAL_BL: 0.85 },
        reviewRequired: false,
        threshold: 0.7,
        modelId: 'NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1',
        revision: '678da240bd46d5a00d5d0f26cd5e4e129685ca71',
        device: 'cpu',
        roi: { x: 0.1, y: 0.1, w: 0.8, h: 0.8 },
        roiMethod: 'manual',
        preprocessingVersion: 'vit-224-v1',
        runtimeVersion: 'transformers-4.57.6',
        elapsedMs: 120,
        warnings: [],
      },
      preprocessing: {
        preprocessId: 'cccccccc-cccc-4ccc-8ccc-cccccccccccc',
        appliedToClassifier: false,
        config: { whiteBalance: 'gray_world', claheEnabled: true, claheClipLimit: 2.0, contrastAlpha: 1.05, denoiseMethod: 'bilateral' },
        previewUrl: '/api/v1/artifacts/33333333-3333-4333-8333-333333333333',
      },
      xai: {
        method: 'gradient_weighted_attention_rollout',
        targetClass: 'CORAL_BL',
        targetScore: 0.85,
        gridSize: [14, 14],
        peakPatch: { row: 6, col: 7 },
        modelId: 'NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1',
        revision: '678da240bd46d5a00d5d0f26cd5e4e129685ca71',
        heatmapUrl: '/api/v1/artifacts/44444444-4444-4444-8444-444444444444',
        elapsedMs: 420,
        disclaimer: 'Class-conditional ViT attribution.',
      },
      taxonomy: {
        status: 'complete',
        level: 'morphology',
        predictedClass: 'branching',
        displayLabel: 'Branching hard coral',
        scores: { branching: 0.82, massive_meandering: 0.1, other_coral: 0.05, table_acropora: 0.03 },
        confidence: 0.82,
        threshold: 0.55,
        reviewRequired: false,
        modelId: 'reefguard-efficientnetv2s-coral-morphology',
        revision: 'ce6fa7f56460e1a8f683e4d73b2858145cf70020',
        device: 'cpu',
        roi: { x: 0.1, y: 0.1, w: 0.8, h: 0.8 },
        elapsedMs: 38,
        warnings: [],
      },
      recommendations: [],
      ruleVersion: 'evidence-v2',
      warnings: [],
    };

    const { rerender } = render(
      <MemoryRouter>
        <SurveyResultView survey={v03Survey} />
      </MemoryRouter>,
    );

    expect(screen.getByText(/ViT Classifier Visual Explainability \(XAI\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Target: CORAL_BL · 14×14 patch grid/i)).toBeInTheDocument();
    expect(screen.getByText(/Branching hard coral/i)).toBeInTheDocument();
    expect(screen.getByText(/appliedToClassifier=false/i)).toBeInTheDocument();

    // Backward-compatible legacy v0.2.1 survey (all v0.3 fields null)
    const legacySurvey: SurveyRecord = {
      ...v03Survey,
      preprocessing: null,
      detection: null,
      taxonomy: null,
      xai: null,
      environmentalModels: null,
    };
    rerender(
      <MemoryRouter>
        <SurveyResultView survey={legacySurvey} />
      </MemoryRouter>,
    );
    expect(screen.queryByText(/ViT Classifier Visual Explainability \(XAI\)/i)).not.toBeInTheDocument();
    expect(screen.getAllByText(/Bleached hard coral/i).length).toBeGreaterThanOrEqual(1);
  });
});
