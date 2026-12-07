import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AppProvider } from '../context/AppContext';
import { AuthProvider } from '../context/AuthContext';
import * as api from '../lib/api';
import * as copernicusApi from '../lib/v03_copernicus';
import { TEST_RESEARCHER_SESSION } from '../test/authHelpers';
import { ClimatePage } from './ClimatePage';

vi.mock('../lib/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/api')>();
  return {
    ...actual,
    fetchHealth: vi.fn(),
    fetchCapabilities: vi.fn(),
    fetchRegions: vi.fn(),
    fetchRegionClimate: vi.fn(),
    getOutlook: vi.fn(),
    refreshOutlook: vi.fn(),
  };
});

vi.mock('../lib/v03_copernicus', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/v03_copernicus')>();
  return {
    ...actual,
    fetchRegionCopernicus: vi.fn(),
    refreshRegionCopernicus: vi.fn(),
  };
});

describe('ClimatePage S13 Official External NOAA 4-Month Outlook', () => {
  beforeEach(() => {
    vi.resetAllMocks();
    vi.mocked(api.fetchCapabilities).mockResolvedValue({
      version: '0.1.0',
      capabilities: {},
    });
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
        <AuthProvider initialSession={TEST_RESEARCHER_SESSION}>
          <AppProvider>
            <ClimatePage />
          </AppProvider>
        </AuthProvider>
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
        <AuthProvider initialSession={TEST_RESEARCHER_SESSION}>
          <AppProvider>
            <ClimatePage />
          </AppProvider>
        </AuthProvider>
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

  it('renders blocked Copernicus disclosure without fetching when credentials are required', async () => {
    vi.mocked(api.fetchCapabilities).mockResolvedValue({
      version: '0.1.0',
      capabilities: {
        copernicus_marine: {
          id: 'copernicus_marine',
          label: 'Copernicus Marine Service Integration',
          category: 'Blocked / Deferred',
          status: 'blocked',
          enabled: false,
          liveIntegrated: false,
          modelId: 'GLOBAL_ANALYSISFORECAST_PHY_001_024',
          license: 'Copernicus Marine Service License',
          disclaimer: 'External Copernicus Marine data requires registered credentials.',
          errorCode: 'CREDENTIALS_REQUIRED',
        },
      },
    });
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
      expect(
        screen.getByText(/Copernicus Marine Ocean Currents, Temperature & Salinity/i),
      ).toBeInTheDocument();
      expect(screen.getByText(/blocked \(CREDENTIALS_REQUIRED\)/i)).toBeInTheDocument();
    });
    expect(copernicusApi.fetchRegionCopernicus).not.toHaveBeenCalled();
  });

  it('renders ready Copernicus charts, resolution caveat, and refreshes on click', async () => {
    vi.mocked(api.fetchCapabilities).mockResolvedValue({
      version: '0.1.0',
      capabilities: {
        copernicus_marine: {
          id: 'copernicus_marine',
          label: 'Copernicus Marine Service Integration',
          category: 'Integrated — External Data Feed (Copernicus Marine)',
          status: 'ready',
          enabled: true,
          liveIntegrated: true,
          modelId: 'GLOBAL_ANALYSISFORECAST_PHY_001_024',
          license: 'Copernicus Marine Service License',
          disclaimer: 'External Copernicus Marine 1/12 deg (~9 km) physical analysis.',
          errorCode: null,
        },
      },
    });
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
    vi.mocked(copernicusApi.fetchRegionCopernicus).mockResolvedValue({
      regionId: 'lakshadweep',
      regionName: 'Lakshadweep, India',
      marker: { lat: 10.325, lon: 72.875 },
      productId: 'GLOBAL_ANALYSISFORECAST_PHY_001_024',
      datasetIds: {
        currents: 'cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m',
        temperature: 'cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m',
        salinity: 'cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m',
      },
      bbox: { minLon: 72.625, maxLon: 73.125, minLat: 10.075, maxLat: 10.575 },
      depthM: 0.494,
      fetchedAt: '2026-12-06T20:00:00Z',
      observationDate: '2026-12-05',
      status: 'cached',
      currentConvention: 'flowing_toward_azimuth_deg_clockwise_from_north',
      resolution: '1/12 degree (~0.083 deg, ~9 km horizontal grid)',
      license: 'Copernicus Marine Service License',
      latest: {
        date: '2026-12-05',
        uoMs: 0.12,
        voMs: 0.16,
        currentSpeedMs: 0.2,
        currentDirDeg: 36.9,
        thetaoC: 28.75,
        soPsu: 34.85,
      },
      rows: [
        {
          date: '2026-12-05',
          uoMs: 0.12,
          voMs: 0.16,
          currentSpeedMs: 0.2,
          currentDirDeg: 36.9,
          thetaoC: 28.75,
          soPsu: 34.85,
        },
      ],
      warnings: ['Regional 1/12° (~9 km) Copernicus Marine model grid mean.'],
      disclaimer: 'Coarse ~9 km resolution.',
      rawSha256: 'abc123def456',
      parserVersion: 'copernicus-cmems-v1',
    });
    vi.mocked(copernicusApi.refreshRegionCopernicus).mockResolvedValue({
      regionId: 'lakshadweep',
      regionName: 'Lakshadweep, India',
      marker: { lat: 10.325, lon: 72.875 },
      productId: 'GLOBAL_ANALYSISFORECAST_PHY_001_024',
      datasetIds: {
        currents: 'cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m',
        temperature: 'cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m',
        salinity: 'cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m',
      },
      bbox: { minLon: 72.625, maxLon: 73.125, minLat: 10.075, maxLat: 10.575 },
      depthM: 0.494,
      fetchedAt: '2026-12-06T20:10:00Z',
      observationDate: '2026-12-06',
      status: 'live',
      currentConvention: 'flowing_toward_azimuth_deg_clockwise_from_north',
      resolution: '1/12 degree (~0.083 deg, ~9 km horizontal grid)',
      license: 'Copernicus Marine Service License',
      latest: {
        date: '2026-12-06',
        uoMs: 0.18,
        voMs: 0.24,
        currentSpeedMs: 0.3,
        currentDirDeg: 36.9,
        thetaoC: 29.05,
        soPsu: 34.92,
      },
      rows: [
        {
          date: '2026-12-06',
          uoMs: 0.18,
          voMs: 0.24,
          currentSpeedMs: 0.3,
          currentDirDeg: 36.9,
          thetaoC: 29.05,
          soPsu: 34.92,
        },
      ],
      warnings: [],
      disclaimer: 'Coarse ~9 km resolution.',
      rawSha256: 'fedcba987654',
      parserVersion: 'copernicus-cmems-v1',
    });

    const user = userEvent.setup();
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
      expect(screen.getByText('0.200 m/s')).toBeInTheDocument();
      expect(screen.getByText('28.75 °C')).toBeInTheDocument();
      expect(screen.getByText('34.85 PSU')).toBeInTheDocument();
      expect(screen.getByRole('heading', { name: /Ocean Current Speed \(hypot\(uo, vo\)\)/i })).toBeInTheDocument();
      expect(screen.getByRole('heading', { name: /Sea Water Temperature \(thetao\)/i })).toBeInTheDocument();
      expect(screen.getByRole('heading', { name: /Sea Water Salinity \(so\)/i })).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /Refresh Copernicus/i }));

    await waitFor(() => {
      expect(copernicusApi.refreshRegionCopernicus).toHaveBeenCalledWith(
        'lakshadweep',
        expect.objectContaining({ days: 90 }),
      );
      expect(screen.getByText('0.300 m/s')).toBeInTheDocument();
      expect(screen.getByText('29.05 °C')).toBeInTheDocument();
      expect(screen.getByText('34.92 PSU')).toBeInTheDocument();
    });
  });
});
