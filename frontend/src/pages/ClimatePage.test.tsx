import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AppProvider } from '../context/AppContext';
import * as api from '../lib/api';
import { ClimatePage } from './ClimatePage';

vi.mock('../lib/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/api')>();
  return {
    ...actual,
    fetchHealth: vi.fn(),
    fetchRegions: vi.fn(),
    fetchRegionClimate: vi.fn(),
    getOutlook: vi.fn(),
    refreshOutlook: vi.fn(),
  };
});

describe('ClimatePage S13 Official External NOAA 4-Month Outlook', () => {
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
      sourceUrl: 'https://www.coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt',
      status: 'cached',
      delayed: false,
      rows: [],
      warnings: [],
      parserVersion: 'noaa-crw-v1',
    });
  });

  it('displays cached/unavailable outlook metadata, external caveat, and refreshes on click', async () => {
    vi.mocked(api.getOutlook).mockResolvedValue({
      status: 'unavailable',
      sourceUrl: 'https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/index_all.php',
      productPageUrl: 'https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/index_all.php',
      productName: 'NOAA Coral Reef Watch 4-Month Coral Bleaching Outlook (CFSv2 v5)',
      resolution: '0.5 degree',
      issuedAt: null,
      validPeriod: null,
      fetchedAt: null,
      rawSha256: null,
      disclaimer: 'External NOAA CFSv2 v5 experimental outlook; not a local ReefGuard LSTM forecast.',
      warnings: ['No cached outlook metadata available yet.'],
    });

    vi.mocked(api.refreshOutlook).mockResolvedValue({
      status: 'live',
      sourceUrl: 'https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/index_all.php',
      productPageUrl: 'https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/index_all.php',
      productName: 'NOAA Coral Reef Watch 4-Month Coral Bleaching Outlook (CFSv2 v5)',
      resolution: '0.5 degree',
      issuedAt: '2026-12-01T15:04:10+00:00',
      validPeriod: null,
      fetchedAt: '2026-12-05T15:10:00+00:00',
      rawSha256: '9d62e8a557d19ebc1c1ee7c684fccb2d13c83080b49278ce40c1a00212a300a0',
      disclaimer: 'External NOAA CFSv2 v5 experimental outlook; not a local ReefGuard LSTM forecast.',
      warnings: [],
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <AppProvider>
          <ClimatePage />
        </AppProvider>
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(
        screen.getByText(/Official External NOAA 4-Month Outlook \(CFSv2 v5\)/i),
      ).toBeInTheDocument();
      expect(screen.getByText(/See official NOAA product page/i)).toBeInTheDocument();
    });

    expect(
      screen.getAllByText(
        /External NOAA CFSv2 v5 experimental outlook; not a local ReefGuard LSTM forecast\./i,
      ).length,
    ).toBeGreaterThanOrEqual(1);

    await user.click(screen.getByRole('button', { name: /Refresh outlook/i }));

    await waitFor(() => {
      expect(screen.getByText('2026-12-01 15:04:10 UTC')).toBeInTheDocument();
      expect(screen.getByText(/9d62e8a557d19ebc/i)).toBeInTheDocument();
    });
  });

  it('surfaces regionsError with ErrorAlert and retries loading regions on click', async () => {
    vi.mocked(api.fetchRegions).mockRejectedValueOnce(
      new api.ApiError({
        status: 503,
        code: 'REGIONS_UNAVAILABLE',
        message: 'Could not read NOAA regions.',
        requestId: 'req-climate-regions-1',
      }),
    );
    vi.mocked(api.getOutlook).mockResolvedValue({
      status: 'unavailable',
      sourceUrl: 'https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/index_all.php',
      productPageUrl: 'https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/index_all.php',
      productName: 'NOAA Coral Reef Watch 4-Month Coral Bleaching Outlook (CFSv2 v5)',
      resolution: '0.5 degree',
      issuedAt: null,
      validPeriod: null,
      fetchedAt: null,
      rawSha256: null,
      disclaimer: 'External NOAA CFSv2 v5 experimental outlook; not a local ReefGuard LSTM forecast.',
      warnings: [],
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <AppProvider>
          <ClimatePage />
        </AppProvider>
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText('Failed to load regions')).toBeInTheDocument();
      expect(screen.getByText(/req-climate-regions-1/)).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /Retry/i }));

    await waitFor(() => {
      expect(screen.queryByText('Failed to load regions')).not.toBeInTheDocument();
      expect(screen.getByRole('option', { name: 'Lakshadweep, India' })).toBeInTheDocument();
    });
  });
});
