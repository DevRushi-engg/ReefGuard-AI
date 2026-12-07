import { authFetch, buildApiUrl, parseApiError } from './api';

export interface SstHorizonPrediction {
  horizonDays: number;
  targetDate: string;
  predictedSstC: number;
  deltaFromLatestC: number;
}

export interface SstBaselineMetrics {
  maeC: number;
  rmseC: number;
}

export interface SstHorizonBenchmark {
  horizonDays: number;
  nTestWindows: number;
  lstm: SstBaselineMetrics;
  persistence: SstBaselineMetrics;
  trainDoyClimatology: SstBaselineMetrics;
  lstmBeatsPersistence: boolean;
  lstmBeatsClimatology: boolean;
}

export interface SstForecastResponse {
  regionId: string;
  stationName: string;
  status: 'ready' | 'insufficient_history' | 'unavailable';
  experimental: boolean;
  modelId: string;
  license: string;
  lookbackDaysRequired: number;
  validConsecutiveDays: number;
  observationDate?: string | null;
  latestSstC?: number | null;
  forecasts: SstHorizonPrediction[];
  benchmarks: SstHorizonBenchmark[];
  disclaimer: string;
  warnings: string[];
}

export async function fetchRegionSstForecast(
  regionId: string,
  options?: { asOf?: string | null; signal?: AbortSignal },
): Promise<SstForecastResponse> {
  const params = new URLSearchParams();
  if (options?.asOf) {
    params.set('as_of', options.asOf);
  }
  const qs = params.toString();
  const path = `/api/v1/regions/${encodeURIComponent(regionId)}/forecast${qs ? `?${qs}` : ''}`;
  const res = await authFetch(buildApiUrl(path), { signal: options?.signal });
  if (!res.ok) {
    throw await parseApiError(res);
  }
  return (await res.json()) as SstForecastResponse;
}
