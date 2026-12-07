import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AppProvider } from '../context/AppContext';
import { AuthProvider } from '../context/AuthContext';
import * as api from '../lib/api';
import { TEST_RESEARCHER_SESSION } from '../test/authHelpers';
import { NewSurveyPage } from './NewSurveyPage';

vi.mock('../lib/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/api')>();
  return {
    ...actual,
    fetchHealth: vi.fn(),
    fetchRegions: vi.fn(),
    uploadImage: vi.fn(),
    segmentUpload: vi.fn(),
    createSurvey: vi.fn(),
  };
});

describe('NewSurveyPage hard-coral confirmation, model readiness, and S11 segmentation gates', () => {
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
          fetchedAt: '2026-12-05T14:00:00Z',
          status: 'cached',
        },
      ],
    });
  });

  it('requires hardCoralConfirmed before advancing past Step 2 and blocks submit if model not ready', async () => {
    vi.mocked(api.fetchHealth).mockResolvedValue({
      status: 'degraded',
      db: { status: 'ok', latencyMs: 1.2 },
      model: {
        status: 'loading',
        modelId: 'NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1',
        revision: '678da240bd46d5a00d5d0f26cd5e4e129685ca71',
        device: 'cpu',
      },
      segmentation: null,
      noaaCache: { regionsCached: 1 },
      version: '0.1.0',
    });

    vi.mocked(api.uploadImage).mockResolvedValue({
      uploadId: '11111111-1111-4111-8111-111111111111',
      width: 224,
      height: 224,
      contentType: 'image/png',
      originalSha256: 'abc123',
      previewUrl: '/api/v1/artifacts/22222222-2222-4222-8222-222222222222',
      expiresAt: '2026-12-06T14:00:00Z',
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

    await waitFor(() => {
      expect(screen.getByText(/Loading local model/i)).toBeInTheDocument();
    });

    const input = document.getElementById('coral-image-file-input') as HTMLInputElement;
    const file = new File([new Uint8Array([1, 2, 3])], 'coral.jpg', { type: 'image/jpeg' });
    await user.upload(input, file);

    await waitFor(() => {
      expect(screen.getByText(/224 × 224 px/i)).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /Continue to ROI selection/i }));
    expect(screen.getByText(/Segmentation unavailable/i)).toBeInTheDocument();

    const nextBtn = screen.getByRole('button', { name: /Review & run analysis/i });
    expect(nextBtn).toBeDisabled();

    const checkbox = screen.getByRole('checkbox', { name: /Hard coral patch confirmed/i });
    await user.click(checkbox);
    expect(nextBtn).toBeEnabled();

    await user.click(nextBtn);
    const submitBtn = screen.getByRole('button', { name: /Run classification & save survey/i });
    expect(submitBtn).toBeDisabled();
  });

  it('runs S11 SegFormer segmentation, allows candidate selection, and still requires hardCoralConfirmed', async () => {
    vi.mocked(api.fetchHealth).mockResolvedValue({
      status: 'ok',
      db: { status: 'ok', latencyMs: 1.0 },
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
      noaaCache: { regionsCached: 1 },
      version: '0.1.0',
    });

    vi.mocked(api.uploadImage).mockResolvedValue({
      uploadId: '11111111-1111-4111-8111-111111111111',
      width: 1024,
      height: 512,
      contentType: 'image/png',
      originalSha256: 'abc123',
      previewUrl: '/api/v1/artifacts/22222222-2222-4222-8222-222222222222',
      expiresAt: '2026-12-06T14:00:00Z',
    });

    vi.mocked(api.segmentUpload).mockResolvedValue({
      segmentationId: '33333333-3333-4333-8333-333333333333',
      uploadId: '11111111-1111-4111-8111-111111111111',
      width: 1024,
      height: 512,
      modelId: 'EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024',
      revision: 'c4bf10da31d01e6d628da7febec9dc52f8c708e4',
      allowlistVersion: 'coralscapes-hard-coral-v1',
      maskUrl: '/api/v1/artifacts/44444444-4444-4444-8444-444444444444',
      overlayUrl: '/api/v1/artifacts/55555555-5555-4555-8555-555555555555',
      visibleHardCoralFraction: 0.1125,
      hardCoralPixelCount: 58982,
      classCounts: [
        {
          classId: 22,
          label: 'branching alive',
          isHardCoral: true,
          pixelCount: 40000,
          fraction: 0.076,
        },
      ],
      roiCandidates: [
        {
          id: 'cand-1',
          x: 0.25,
          y: 0.2,
          w: 0.3,
          h: 0.4,
          pixelBox: { x0: 256, y0: 102, x1: 564, y1: 307 },
          occupancy: 0.78,
          meetsOccupancyThreshold: true,
          hardCoralPixels: 49000,
        },
      ],
      elapsedMs: 3200,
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
    await user.upload(
      input,
      new File([new Uint8Array([1, 2, 3])], 'scene.png', { type: 'image/png' }),
    );
    await waitFor(() => {
      expect(screen.getByText(/1024 × 512 px/i)).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /Continue to ROI selection/i }));

    const segBtn = screen.getByRole('button', {
      name: /Run experimental segmentation \(SegFormer\)/i,
    });
    await user.click(segBtn);

    await waitFor(() => {
      expect(
        screen.getByText(/Visible image pixel fraction \(not reef-wide coverage\)/i),
      ).toBeInTheDocument();
    });
    expect(screen.getByText('11.25%')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /SegFormer mask overlay/i })).toHaveAttribute(
      'aria-pressed',
      'true',
    );

    const candBtn = screen.getByRole('button', { name: /cand-1 · 308×205 px/i });
    await user.click(candBtn);
    expect(candBtn).toHaveAttribute('aria-pressed', 'true');

    // Hard-coral confirmation still strictly required even after selecting SegFormer candidate
    const nextBtn = screen.getByRole('button', { name: /Review & run analysis/i });
    expect(nextBtn).toBeDisabled();

    await user.click(screen.getByRole('checkbox', { name: /Hard coral patch confirmed/i }));
    expect(nextBtn).toBeEnabled();
    await user.click(nextBtn);
    expect(screen.getByText(/Yes \(segmentation_assisted\)/i)).toBeInTheDocument();
  });

  it('surfaces healthError and regionsError with ErrorAlert + retry and never shows Checking… on health failure', async () => {
    vi.mocked(api.fetchHealth).mockRejectedValueOnce(
      new api.ApiError({
        status: 503,
        code: 'HEALTH_UNAVAILABLE',
        message: 'Backend health endpoint failed.',
        requestId: 'req-health-err-1',
      }),
    );
    vi.mocked(api.fetchRegions).mockRejectedValueOnce(
      new api.ApiError({
        status: 500,
        code: 'REGIONS_FAILED',
        message: 'Failed to read regions table.',
        requestId: 'req-regions-err-2',
      }),
    );
    vi.mocked(api.uploadImage).mockResolvedValue({
      uploadId: '11111111-1111-4111-8111-111111111111',
      width: 224,
      height: 224,
      contentType: 'image/png',
      originalSha256: 'abc123',
      previewUrl: '/api/v1/artifacts/22222222-2222-4222-8222-222222222222',
      expiresAt: '2026-12-06T14:00:00Z',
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

    await waitFor(() => {
      expect(screen.getByText('Failed to load system health')).toBeInTheDocument();
      expect(screen.getByText(/req-health-err-1/)).toBeInTheDocument();
      expect(screen.getByText('Failed to load regions')).toBeInTheDocument();
      expect(screen.getByText(/req-regions-err-2/)).toBeInTheDocument();
    });

    expect(screen.queryByText(/Loading local model/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Checking…/i)).not.toBeInTheDocument();

    // Advance to Step 3 to verify Vision Model Status does not masquerade as "Checking…"
    const input = document.getElementById('coral-image-file-input') as HTMLInputElement;
    await user.upload(
      input,
      new File([new Uint8Array([1, 2, 3])], 'coral.jpg', { type: 'image/jpeg' }),
    );
    await waitFor(() => {
      expect(screen.getByText(/224 × 224 px/i)).toBeInTheDocument();
    });
    await user.click(screen.getByRole('button', { name: /Continue to ROI selection/i }));
    await user.click(screen.getByRole('checkbox', { name: /Hard coral patch confirmed/i }));
    await user.click(screen.getByRole('button', { name: /Review & run analysis/i }));

    expect(screen.queryByText(/Checking…/i)).not.toBeInTheDocument();
    expect(screen.getByText(/Unavailable \(HEALTH_UNAVAILABLE\)/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Run classification & save survey/i })).toBeDisabled();

    // Retry recovers system state
    vi.mocked(api.fetchHealth).mockResolvedValueOnce({
      status: 'ok',
      db: { status: 'ok', latencyMs: 1.0 },
      model: {
        status: 'ready',
        modelId: 'NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1',
        revision: '678da240bd46d5a00d5d0f26cd5e4e129685ca71',
        device: 'cpu',
      },
      segmentation: null,
      noaaCache: { regionsCached: 1 },
      version: '0.1.0',
    });
    vi.mocked(api.fetchRegions).mockResolvedValueOnce({
      regions: [
        {
          id: 'lakshadweep',
          name: 'Lakshadweep, India',
          marker: { lat: 10.325, lon: 72.875 },
          sourceUrl: 'https://www.coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt',
          latestObservationDate: '2026-12-03',
          fetchedAt: '2026-12-05T14:00:00Z',
          status: 'cached',
        },
      ],
    });

    const retryButtons = screen.getAllByRole('button', { name: /Retry/i });
    await user.click(retryButtons[0]);

    await waitFor(() => {
      expect(screen.queryByText('Failed to load system health')).not.toBeInTheDocument();
      expect(screen.queryByText('Failed to load regions')).not.toBeInTheDocument();
      expect(
        screen.getByText(/NMFS-OSI\/noaa-esd-coral-bleaching-vit-classifier-v1 \(ready\)/i),
      ).toBeInTheDocument();
    });
    expect(screen.getByRole('button', { name: /Run classification & save survey/i })).toBeEnabled();
  });
});
