import { render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AppProvider } from '../context/AppContext';
import { AuthProvider } from '../context/AuthContext';
import * as api from '../lib/api';
import { TEST_RESEARCHER_SESSION } from '../test/authHelpers';
import { OverviewPage } from './OverviewPage';

vi.mock('../components/LeafletStationMap', () => ({
  LeafletStationMap: () => <div data-testid="leaflet-map-stub">Map</div>,
}));

vi.mock('../lib/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/api')>();
  return {
    ...actual,
    fetchHealth: vi.fn(),
    fetchRegions: vi.fn(),
    fetchRegionClimate: vi.fn(),
    fetchSurveys: vi.fn(),
  };
});

describe('OverviewPage empty and populated states', () => {
  beforeEach(() => {
    vi.resetAllMocks();
    vi.mocked(api.fetchHealth).mockResolvedValue({
      status: 'ok',
      db: { status: 'ok', latencyMs: 1.0 },
      model: {
        status: 'ready',
        modelId: 'NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1',
        revision: '678da240bd46d5a00d5d0f26cd5e4e129685ca71',
        device: 'cpu',
      },
      noaaCache: { regionsCached: 1 },
      version: '0.1.0',
    });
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
    vi.mocked(api.fetchRegionClimate).mockResolvedValue({
      stationId: 'lakshadweep',
      stationName: 'Lakshadweep, India',
      marker: { lat: 10.325, lon: 72.875 },
      sourceUrl: 'https://www.coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt',
      fetchedAt: '2026-12-05T14:00:00Z',
      observationDate: '2026-12-03',
      status: 'cached',
      delayed: false,
      latest: {
        date: '2026-12-03',
        sst_c: 30.35,
        anomaly_c: 1.96,
        hotspot_c: 0.43,
        dhw_c_weeks: 0.0,
        alert_code: 1,
      },
      latestAlertLabel: 'Bleaching Watch',
      rows: [
        {
          date: '2026-12-03',
          sst_c: 30.35,
          anomaly_c: 1.96,
          hotspot_c: 0.43,
          dhw_c_weeks: 0.0,
          alert_code: 1,
        },
      ],
      warnings: [],
      rawSha256: 'dbed6d982c1fa42b',
      parserVersion: 'noaa-crw-v1',
    });
  });

  it('shows "No surveys yet." and hides classification distribution chart when DB has 0 surveys', async () => {
    vi.mocked(api.fetchSurveys).mockResolvedValue({
      items: [],
      total: 0,
      limit: 50,
      offset: 0,
    });

    render(
      <MemoryRouter>
        <AuthProvider initialSession={TEST_RESEARCHER_SESSION}>
          <AppProvider>
            <OverviewPage />
          </AppProvider>
        </AuthProvider>
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText('No surveys yet.')).toBeInTheDocument();
      expect(screen.getAllByText('30.35 °C').length).toBeGreaterThanOrEqual(1);
    });
    expect(screen.queryByText(/Saved Patch Classification Breakdown/i)).not.toBeInTheDocument();
  });

  it('renders classification distribution chart with counts/denominators when valid surveys exist', async () => {
    vi.mocked(api.fetchSurveys).mockResolvedValue({
      items: [
        {
          id: 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',
          createdAt: '2026-12-05T14:30:00Z',
          status: 'complete',
          image: {
            uploadId: 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
            width: 224,
            height: 224,
            originalSha256: 'abc',
            previewUrl: '/api/v1/artifacts/1',
            cropUrl: '/api/v1/artifacts/2',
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
            scores: { CORAL: 0.2, CORAL_BL: 0.8 },
            reviewRequired: false,
            threshold: 0.7,
            modelId: 'NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1',
            revision: '678da240bd46d5a00d5d0f26cd5e4e129685ca71',
            device: 'cpu',
            roi: { x: 0, y: 0, w: 1, h: 1 },
            roiMethod: 'manual',
            preprocessingVersion: 'vit-224-v1',
            runtimeVersion: 'transformers-4.57.6',
            elapsedMs: 140,
            warnings: [],
          },
          recommendations: [],
          ruleVersion: 'evidence-v1',
          warnings: [],
        },
      ],
      total: 1,
      limit: 50,
      offset: 0,
    });

    render(
      <MemoryRouter>
        <AuthProvider initialSession={TEST_RESEARCHER_SESSION}>
          <AppProvider>
            <OverviewPage />
          </AppProvider>
        </AuthProvider>
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText(/Saved Patch Classification Breakdown/i)).toBeInTheDocument();
      expect(screen.getByText(/Saved local surveys: 1 total/i)).toBeInTheDocument();
    });
  });
});
