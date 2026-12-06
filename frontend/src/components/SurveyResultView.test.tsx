import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import * as api from '../lib/api';
import type { SurveyRecord } from '../types/api';
import { SurveyResultView } from './SurveyResultView';

vi.mock('../lib/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/api')>();
  return {
    ...actual,
    downloadSurveyReportPdf: vi.fn(),
  };
});

const SAMPLE_SURVEY: SurveyRecord = {
  id: '99999999-9999-4999-8999-999999999999',
  createdAt: '2026-12-05T15:00:00Z',
  status: 'complete',
  image: {
    uploadId: '88888888-8888-4888-8888-888888888888',
    width: 1024,
    height: 512,
    originalSha256: 'deadbeef1234',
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
    rawLabel: 'CORAL',
    displayLabel: 'Healthy hard coral',
    scores: { CORAL: 0.91, CORAL_BL: 0.09 },
    reviewRequired: false,
    threshold: 0.7,
    modelId: 'NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1',
    revision: '678da240bd46d5a00d5d0f26cd5e4e129685ca71',
    device: 'cpu',
    roi: { x: 0.25, y: 0.2, w: 0.3, h: 0.4 },
    roiMethod: 'segmentation_assisted',
    preprocessingVersion: 'vit-224-v1',
    runtimeVersion: 'transformers-4.57.6',
    elapsedMs: 145,
    warnings: [],
  },
  segmentation: {
    segmentationId: '33333333-3333-4333-8333-333333333333',
    allowlistVersion: 'coralscapes-hard-coral-v1',
    visibleHardCoralFraction: 0.1125,
    hardCoralPixelCount: 58982,
    overlayUrl: '/api/v1/artifacts/55555555-5555-4555-8555-555555555555',
    classCounts: [
      { classId: 22, label: 'branching alive', isHardCoral: true, pixelCount: 40000, fraction: 0.076 },
    ],
  },
  recommendations: [],
  ruleVersion: 'evidence-v1',
  warnings: [],
};

describe('SurveyResultView S11 summary and S12 PDF export', () => {
  beforeEach(() => {
    vi.resetAllMocks();
  });

  it('renders segmentation summary and shows ErrorAlert with requestId if PDF export fails', async () => {
    vi.mocked(api.downloadSurveyReportPdf).mockRejectedValueOnce(
      new api.ApiError({
        status: 503,
        code: 'REPORT_EXPORT_UNAVAILABLE',
        message: 'PDF export disabled.',
        requestId: 'pdf-req-42',
      }),
    );

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <SurveyResultView survey={SAMPLE_SURVEY} />
      </MemoryRouter>,
    );

    expect(screen.getByText(/Experimental SegFormer Segmentation \(P1\)/i)).toBeInTheDocument();
    expect(screen.getByText('11.25%')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Export PDF report/i }));

    await waitFor(() => {
      expect(screen.getByText('PDF export disabled.')).toBeInTheDocument();
      expect(screen.getByText(/Request ID: pdf-req-42/i)).toBeInTheDocument();
    });
  });
});
