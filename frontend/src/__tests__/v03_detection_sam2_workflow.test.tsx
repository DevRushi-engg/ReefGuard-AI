import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { SurveyResultView } from '../components/SurveyResultView';
import { AppProvider } from '../context/AppContext';
import { AuthProvider } from '../context/AuthContext';
import * as api from '../lib/api';
import * as detTaxApi from '../lib/v03_detection_taxonomy';
import * as visionV03Api from '../lib/v03_vision';
import { NewSurveyPage } from '../pages/NewSurveyPage';
import { TEST_RESEARCHER_SESSION } from '../test/authHelpers';
import type { CapabilitiesResponse, HealthResponse, SurveyRecord } from '../types/api';

vi.mock('../lib/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/api')>();
  return {
    ...actual,
    fetchHealth: vi.fn(),
    fetchCapabilities: vi.fn(),
    fetchRegions: vi.fn(),
    uploadImage: vi.fn(),
    segmentUpload: vi.fn(),
    createSurvey: vi.fn(),
  };
});

vi.mock('../lib/v03_vision', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/v03_vision')>();
  return {
    ...actual,
    segmentUploadSam2: vi.fn(),
  };
});

vi.mock('../lib/v03_detection_taxonomy', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/v03_detection_taxonomy')>();
  return {
    ...actual,
    detectUploadCoral: vi.fn(),
  };
});

function buildCapabilities(
  coralDetectionOverride: Partial<CapabilitiesResponse['capabilities']['coral_detection']>,
): CapabilitiesResponse['capabilities'] {
  return {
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
    coral_detection: {
      id: 'coral_detection',
      label: 'YOLO11 Coral Region Detection',
      category: 'Integrated — Custom Trained & Validated',
      status: 'ready',
      enabled: true,
      liveIntegrated: true,
      modelId: 'yolo11n-coral-reefguard-v03',
      revision: 'abc123def456',
      license: 'agpl-3.0',
      disclaimer: 'Candidate localization boxes only.',
      errorCode: null,
      ...coralDetectionOverride,
    },
  };
}

function buildHealth(
  caps: CapabilitiesResponse['capabilities'],
): HealthResponse {
  return {
    status: 'ok',
    db: { status: 'ok', latencyMs: 1.1 },
    model: {
      status: 'ready',
      modelId: 'NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1',
      revision: '678da240bd46d5a00d5d0f26cd5e4e129685ca71',
      device: 'cpu',
    },
    segmentation: null,
    noaaCache: { regionsCached: 1 },
    version: '0.3.0',
    capabilities: caps,
  };
}

describe('Milestone M1 YOLO11 -> SAM2.1 -> Survey Workflow', () => {
  beforeEach(() => {
    vi.resetAllMocks();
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

  it('executes upload -> YOLO11 detect -> select box -> Prompt SAM2.1 -> confirm -> submit survey', async () => {
    const caps = buildCapabilities({ status: 'ready', enabled: true, liveIntegrated: true });
    vi.mocked(api.fetchHealth).mockResolvedValue(buildHealth(caps));
    vi.mocked(api.fetchCapabilities).mockResolvedValue({ version: '0.3.0', capabilities: caps });

    const uploadId = '11111111-1111-4111-8111-111111111111';
    const detectionId = '22222222-2222-4222-8222-222222222222';
    const sam2SegId = '33333333-3333-4333-8333-333333333333';

    vi.mocked(api.uploadImage).mockResolvedValue({
      uploadId,
      width: 2048,
      height: 1024,
      contentType: 'image/png',
      originalSha256: 'deadbeef01234567',
      previewUrl: '/api/v1/artifacts/aaaa1111-1111-4111-8111-111111111111',
      expiresAt: '2026-12-07T14:00:00Z',
    });

    const box1 = {
      id: 'det-1',
      x: 0.1,
      y: 0.15,
      w: 0.2,
      h: 0.25,
      confidence: 0.88,
      label: 'hard_coral',
    };
    const box2 = {
      id: 'det-2',
      x: 0.45,
      y: 0.3,
      w: 0.3,
      h: 0.35,
      confidence: 0.74,
      label: 'hard_coral',
    };

    vi.mocked(detTaxApi.detectUploadCoral).mockResolvedValue({
      detectionId,
      uploadId,
      width: 2048,
      height: 1024,
      modelId: 'yolo11n-coral-reefguard-v03',
      revision: 'abc123def456',
      confidenceThreshold: 0.25,
      boxes: [box1, box2],
      overlayUrl: '/api/v1/artifacts/bbbb2222-2222-4222-8222-222222222222',
      elapsedMs: 42.5,
      warnings: [],
    });

    vi.mocked(visionV03Api.segmentUploadSam2).mockResolvedValue({
      segmentationId: sam2SegId,
      uploadId,
      width: 2048,
      height: 1024,
      modelId: 'facebook/sam2.1-hiera-tiny',
      revision: 'de431c4043854a71d8101e17995dfe596bf101a5',
      maskUrl: '/api/v1/artifacts/cccc3333-3333-4333-8333-333333333333',
      overlayUrl: '/api/v1/artifacts/dddd4444-4444-4444-8444-444444444444',
      hardCoralPixelCount: 185000,
      visibleSelectedFraction: 0.0882,
      roiCandidate: { x: 0.46, y: 0.31, w: 0.28, h: 0.33 },
      predictedIou: 0.912,
      elapsedMs: 118.4,
      warnings: [],
    });

    const savedSurvey: SurveyRecord = {
      id: '99999999-9999-4999-8999-999999999999',
      createdAt: '2026-12-06T19:45:00Z',
      status: 'complete',
      image: {
        uploadId,
        width: 2048,
        height: 1024,
        originalSha256: 'deadbeef01234567',
        previewUrl: '/api/v1/artifacts/aaaa1111-1111-4111-8111-111111111111',
        cropUrl: '/api/v1/artifacts/eeee5555-5555-4555-8555-555555555555',
      },
      imageOrigin: { provenance: 'unknown' },
      environmentRegionId: 'lakshadweep',
      pairingConfirmed: false,
      pairingStatus: 'unpaired',
      notes: '',
      health: {
        status: 'complete',
        rawLabel: 'CORAL',
        displayLabel: 'Healthy hard coral',
        scores: { CORAL: 0.92, CORAL_BL: 0.08 },
        reviewRequired: false,
        threshold: 0.7,
        modelId: 'NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1',
        revision: '678da240bd46d5a00d5d0f26cd5e4e129685ca71',
        device: 'cpu',
        roi: { x: box2.x, y: box2.y, w: box2.w, h: box2.h },
        roiMethod: 'segmentation_assisted',
        preprocessingVersion: 'vit-224-v1',
        runtimeVersion: 'transformers-4.57.6',
        elapsedMs: 85.0,
        warnings: [],
      },
      segmentation: {
        segmentationId: sam2SegId,
        method: 'sam2_prompt',
        modelId: 'facebook/sam2.1-hiera-tiny',
        revision: 'de431c4043854a71d8101e17995dfe596bf101a5',
        overlayUrl: '/api/v1/artifacts/dddd4444-4444-4444-8444-444444444444',
        visibleSelectedFraction: 0.0882,
        hardCoralPixelCount: 185000,
        predictedIou: 0.912,
        prompt: {
          points: [],
          box: { x: box2.x, y: box2.y, w: box2.w, h: box2.h },
          preprocessId: null,
        },
      },
      detection: {
        detectionId,
        modelId: 'yolo11n-coral-reefguard-v03',
        revision: 'abc123def456',
        confidenceThreshold: 0.25,
        selectedBoxId: 'det-2',
        boxes: [box1, box2],
      },
      recommendations: [],
      ruleVersion: 'evidence-v2',
      warnings: [],
    };
    vi.mocked(api.createSurvey).mockResolvedValue(savedSurvey);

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

    // 1. Upload image
    const input = document.getElementById('coral-image-file-input') as HTMLInputElement;
    await user.upload(
      input,
      new File([new Uint8Array([1, 2, 3])], 'reef_scene.png', { type: 'image/png' }),
    );
    await waitFor(() => {
      expect(screen.getByText(/2048 × 1024 px/i)).toBeInTheDocument();
    });

    // Advance to Step 2
    await user.click(screen.getByRole('button', { name: /Continue to ROI selection/i }));
    const detectBtn = await screen.findByRole('button', { name: /Detect Coral Regions/i });
    await user.click(detectBtn);

    await waitFor(() => {
      expect(detTaxApi.detectUploadCoral).toHaveBeenCalledWith(uploadId, {
        confidenceThreshold: 0.25,
        preprocessId: null,
      });
    });

    // 2. Select YOLO11 box det-2
    const box2Pill = await screen.findByRole('button', { name: /det-2 · hard_coral/i });
    await user.click(box2Pill);
    expect(box2Pill).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByText(/YOLO11 box: det-2/i)).toBeInTheDocument();

    // 3. Click "Prompt SAM2.1 from Selected Box"
    const promptSam2Btn = screen.getByRole('button', {
      name: /Prompt SAM2\.1 from Selected Box/i,
    });
    await user.click(promptSam2Btn);

    await waitFor(() => {
      expect(visionV03Api.segmentUploadSam2).toHaveBeenCalledWith(uploadId, {
        points: [],
        box: { x: box2.x, y: box2.y, w: box2.w, h: box2.h },
        preprocessId: null,
      });
    });
    await waitFor(() => {
      expect(screen.getByText(/IoU score 0\.912/i)).toBeInTheDocument();
    });

    // 4. Confirm hard coral & submit survey
    await user.click(screen.getByRole('checkbox', { name: /Hard coral patch confirmed/i }));
    await user.click(screen.getByRole('button', { name: /Review & run analysis/i }));
    await user.click(screen.getByRole('button', { name: /Run classification & save survey/i }));

    await waitFor(() => {
      expect(api.createSurvey).toHaveBeenCalledTimes(1);
    });
    const sentPayload = vi.mocked(api.createSurvey).mock.calls[0][0];
    expect(sentPayload.uploadId).toBe(uploadId);
    expect(sentPayload.detectionId).toBe(detectionId);
    expect(sentPayload.selectedDetectionBoxId).toBe('det-2');
    expect(sentPayload.sam2SegmentationId).toBe(sam2SegId);
    expect(sentPayload.roiMethod).toBe('segmentation_assisted');
    expect(sentPayload.hardCoralConfirmed).toBe(true);

    // Step 4 renders saved SurveyResultView with detection + SAM2 provenance
    await waitFor(() => {
      expect(screen.getByText(/Coral Region Detection Provenance \(YOLO11\)/i)).toBeInTheDocument();
      expect(screen.getByText(/det-2/)).toBeInTheDocument();
      expect(screen.getByText(/Experimental SAM2\.1 Prompt Segmentation/i)).toBeInTheDocument();
    });
  });

  it('SurveyResultView renders saved detection and nested sam2Prompt provenance', () => {
    const surveyWithBoth: SurveyRecord = {
      id: 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',
      createdAt: '2026-12-06T18:00:00Z',
      status: 'complete',
      image: {
        uploadId: 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
        width: 2048,
        height: 1024,
        originalSha256: 'deadbeef9999',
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
        scores: { CORAL: 0.14, CORAL_BL: 0.86 },
        reviewRequired: false,
        threshold: 0.7,
        modelId: 'NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1',
        revision: '678da240bd46d5a00d5d0f26cd5e4e129685ca71',
        device: 'cpu',
        roi: { x: 0.4, y: 0.3, w: 0.25, h: 0.3 },
        roiMethod: 'segmentation_assisted',
        preprocessingVersion: 'vit-224-v1',
        runtimeVersion: 'transformers-4.57.6',
        elapsedMs: 95,
        warnings: [],
      },
      segmentation: {
        segmentationId: '33333333-3333-4333-8333-333333333333',
        allowlistVersion: 'coralscapes-hard-coral-v1',
        visibleHardCoralFraction: 0.142,
        hardCoralPixelCount: 297795,
        overlayUrl: '/api/v1/artifacts/44444444-4444-4444-8444-444444444444',
        sam2Prompt: {
          segmentationId: '55555555-5555-4555-8555-555555555555',
          method: 'sam2_prompt',
          modelId: 'facebook/sam2.1-hiera-tiny',
          visibleSelectedFraction: 0.065,
          predictedIou: 0.884,
          prompt: {
            points: [{ x: 0.5, y: 0.45, label: 1 }],
            box: { x: 0.4, y: 0.3, w: 0.25, h: 0.3 },
          },
        },
      },
      detection: {
        detectionId: '66666666-6666-4666-8666-666666666666',
        modelId: 'yolo11n-coral-reefguard-v03',
        revision: 'cafebabe1234',
        confidenceThreshold: 0.25,
        selectedBoxId: 'det-2',
        boxes: [
          { id: 'det-1', x: 0.05, y: 0.1, w: 0.15, h: 0.2, confidence: 0.9, label: 'hard_coral' },
          { id: 'det-2', x: 0.4, y: 0.3, w: 0.25, h: 0.3, confidence: 0.81, label: 'hard_coral' },
        ],
      },
      recommendations: [],
      ruleVersion: 'evidence-v2',
      warnings: [],
    };

    render(
      <MemoryRouter>
        <SurveyResultView survey={surveyWithBoth} />
      </MemoryRouter>,
    );

    expect(screen.getByText(/Coral Region Detection Provenance \(YOLO11\)/i)).toBeInTheDocument();
    expect(screen.getByText(/yolo11n-coral-reefguard-v03@cafebabe1234/i)).toBeInTheDocument();
    expect(screen.getByText('det-2')).toBeInTheDocument();
    expect(screen.getByText(/\(hard_coral, 81\.0%\)/i)).toBeInTheDocument();

    expect(screen.getByText(/SAM2\.1 Prompt Refinement/i)).toBeInTheDocument();
    expect(screen.getByText(/6\.50%/)).toBeInTheDocument();
    expect(screen.getByText(/IoU 0\.884/)).toBeInTheDocument();
    expect(screen.getByText(/1 pt\(s\) · box \(0\.400, 0\.300, 0\.250, 0\.300\)/i)).toBeInTheDocument();
  });

  it('omits DetectionOverlayPanel completely when coral_detection.liveIntegrated is false', async () => {
    const caps = buildCapabilities({
      status: 'experimental',
      enabled: true,
      liveIntegrated: false,
      errorCode: 'DETECTION_GATE_NOT_MET',
    });
    vi.mocked(api.fetchHealth).mockResolvedValue(buildHealth(caps));
    vi.mocked(api.fetchCapabilities).mockResolvedValue({ version: '0.3.0', capabilities: caps });
    vi.mocked(api.uploadImage).mockResolvedValue({
      uploadId: '11111111-1111-4111-8111-111111111111',
      width: 512,
      height: 512,
      contentType: 'image/png',
      originalSha256: 'abc123',
      previewUrl: '/api/v1/artifacts/22222222-2222-4222-8222-222222222222',
      expiresAt: '2026-12-07T14:00:00Z',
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
    await user.upload(
      input,
      new File([new Uint8Array([1, 2, 3])], 'coral.png', { type: 'image/png' }),
    );
    await waitFor(() => {
      expect(screen.getByText(/512 × 512 px/i)).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /Continue to ROI selection/i }));

    expect(
      screen.queryByRole('region', { name: /YOLO11 coral colony region detection/i }),
    ).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Detect Coral Regions/i })).not.toBeInTheDocument();
    // SAM2.1 remains available without dead YOLO buttons
    expect(screen.getByText(/SAM2\.1 Promptable Foreground Mask/i)).toBeInTheDocument();
  });
});
