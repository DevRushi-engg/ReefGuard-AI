import { authFetch, buildApiUrl, parseApiError } from './api';
import type { ClimateStatus, GeoMarker } from '../types/api';

export interface CopernicusBbox {
  minLon: number;
  maxLon: number;
  minLat: number;
  maxLat: number;
}

export interface CopernicusRow {
  date: string;
  uoMs?: number | null;
  voMs?: number | null;
  currentSpeedMs?: number | null;
  currentDirDeg?: number | null;
  thetaoC?: number | null;
  soPsu?: number | null;
}

export interface CopernicusResult {
  regionId: string;
  regionName: string;
  marker?: GeoMarker | null;
  productId: string;
  datasetIds: Record<string, string>;
  bbox?: CopernicusBbox | null;
  depthM?: number | null;
  fetchedAt?: string | null;
  observationDate?: string | null;
  status: ClimateStatus;
  currentConvention: string;
  resolution: string;
  license: string;
  latest?: CopernicusRow | null;
  rows: CopernicusRow[];
  warnings: string[];
  disclaimer: string;
  rawSha256?: string | null;
  rawArtifactId?: string | null;
  parserVersion: string;
}

export async function fetchRegionCopernicus(
  regionId: string,
  opts: { days?: number; asOf?: string | null; signal?: AbortSignal } = {},
): Promise<CopernicusResult> {
  const params = new URLSearchParams();
  if (opts.days !== undefined) params.set('days', String(opts.days));
  if (opts.asOf) params.set('as_of', opts.asOf);
  const qs = params.toString();
  const res = await authFetch(
    buildApiUrl(`/api/v1/regions/${encodeURIComponent(regionId)}/copernicus${qs ? `?${qs}` : ''}`),
    { signal: opts.signal },
  );
  if (!res.ok) {
    throw await parseApiError(res);
  }
  return (await res.json()) as CopernicusResult;
}

export async function refreshRegionCopernicus(
  regionId: string,
  opts: { days?: number; signal?: AbortSignal } = {},
): Promise<CopernicusResult> {
  const params = new URLSearchParams();
  if (opts.days !== undefined) params.set('days', String(opts.days));
  const qs = params.toString();
  const res = await authFetch(
    buildApiUrl(
      `/api/v1/regions/${encodeURIComponent(regionId)}/copernicus/refresh${qs ? `?${qs}` : ''}`,
    ),
    {
      method: 'POST',
      signal: opts.signal,
    },
  );
  if (!res.ok) {
    throw await parseApiError(res);
  }
  return (await res.json()) as CopernicusResult;
}
