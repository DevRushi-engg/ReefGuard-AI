import { authFetch, buildApiUrl, parseApiError } from './api';
import type { RoiBox } from '../types/api';

export type CapabilityStatus =
  | 'ready'
  | 'experimental'
  | 'disabled'
  | 'unavailable'
  | 'failed'
  | 'blocked';

export interface CapabilityInfo {
  id: string;
  label: string;
  category: string;
  status: CapabilityStatus;
  enabled: boolean;
  liveIntegrated: boolean;
  modelId?: string | null;
  revision?: string | null;
  license?: string | null;
  disclaimer: string;
  errorCode?: string | null;
}

export interface CapabilitiesResponse {
  version: string;
  capabilities: Record<string, CapabilityInfo>;
}

export interface PreprocessConfig {
  whiteBalance: 'none' | 'gray_world' | 'shades_of_gray';
  claheEnabled: boolean;
  claheClipLimit: number;
  claheTileGridSize: number;
  contrastAlpha: number;
  denoiseMethod: 'none' | 'bilateral' | 'gaussian';
  denoiseStrength: number;
}

export const DEFAULT_PREPROCESS_CONFIG: PreprocessConfig = {
  whiteBalance: 'gray_world',
  claheEnabled: true,
  claheClipLimit: 2.0,
  claheTileGridSize: 8,
  contrastAlpha: 1.05,
  denoiseMethod: 'bilateral',
  denoiseStrength: 5,
};

export interface PreprocessResponse {
  preprocessId: string;
  uploadId: string;
  width: number;
  height: number;
  previewUrl: string;
  config: PreprocessConfig;
  appliedToClassifier: boolean;
  elapsedMs: number;
  warnings: string[];
}

export interface Sam2Point {
  x: number;
  y: number;
  label: 0 | 1;
}

export interface Sam2SegmentRequest {
  points: Sam2Point[];
  box?: RoiBox | null;
  preprocessId?: string | null;
}

export interface Sam2SegmentResponse {
  segmentationId: string;
  uploadId: string;
  width: number;
  height: number;
  modelId: string;
  revision: string;
  maskUrl: string;
  overlayUrl: string;
  hardCoralPixelCount: number;
  visibleSelectedFraction: number;
  roiCandidate?: RoiBox | null;
  predictedIou?: number | null;
  elapsedMs: number;
  warnings: string[];
}

async function requestV03Json<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await authFetch(buildApiUrl(path), init);
  if (!res.ok) {
    throw await parseApiError(res);
  }
  return (await res.json()) as T;
}

export function fetchCapabilities(signal?: AbortSignal): Promise<CapabilitiesResponse> {
  return requestV03Json<CapabilitiesResponse>('/api/v1/capabilities', { signal });
}

export function preprocessUpload(
  uploadId: string,
  config: PreprocessConfig,
  signal?: AbortSignal,
): Promise<PreprocessResponse> {
  return requestV03Json<PreprocessResponse>(
    `/api/v1/uploads/${encodeURIComponent(uploadId)}/preprocess`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
      signal,
    },
  );
}

export function segmentUploadSam2(
  uploadId: string,
  payload: Sam2SegmentRequest,
  signal?: AbortSignal,
): Promise<Sam2SegmentResponse> {
  return requestV03Json<Sam2SegmentResponse>(
    `/api/v1/uploads/${encodeURIComponent(uploadId)}/segment-sam2`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    },
  );
}
