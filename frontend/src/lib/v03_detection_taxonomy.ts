import { authFetch, buildApiUrl, parseApiError } from './api';
import type { RoiBox } from '../types/api';

export interface DetectionRequestPayload {
  confidenceThreshold?: number | null;
  preprocessId?: string | null;
}

export interface DetectionBox {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
  confidence: number;
  label: string;
}

export interface DetectionResponse {
  detectionId: string;
  uploadId: string;
  width: number;
  height: number;
  modelId: string;
  revision: string;
  confidenceThreshold: number;
  boxes: DetectionBox[];
  overlayUrl: string;
  elapsedMs: number;
  warnings: string[];
}

export interface TaxonomyRequestPayload {
  roi: RoiBox;
  hardCoralConfirmed: boolean;
  preprocessId?: string | null;
}

export interface TaxonomyResponse {
  taxonomyId: string;
  uploadId: string;
  status: 'complete' | 'unavailable' | 'failed';
  level: 'genus' | 'morphology';
  predictedClass: string;
  displayLabel: string;
  scores: Record<string, number>;
  confidence: number;
  threshold: number;
  reviewRequired: boolean;
  modelId: string;
  revision: string;
  device: string;
  roi: RoiBox;
  elapsedMs: number;
  warnings: string[];
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await authFetch(buildApiUrl(path), init);
  if (!res.ok) {
    throw await parseApiError(res);
  }
  return (await res.json()) as T;
}

export function detectUploadCoral(
  uploadId: string,
  payload: DetectionRequestPayload = {},
  signal?: AbortSignal,
): Promise<DetectionResponse> {
  return requestJson<DetectionResponse>(
    `/api/v1/uploads/${encodeURIComponent(uploadId)}/detect`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    },
  );
}

export function classifyUploadTaxonomy(
  uploadId: string,
  payload: TaxonomyRequestPayload,
  signal?: AbortSignal,
): Promise<TaxonomyResponse> {
  return requestJson<TaxonomyResponse>(
    `/api/v1/uploads/${encodeURIComponent(uploadId)}/classify-taxonomy`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    },
  );
}
