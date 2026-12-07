import type {
  CapabilitiesResponse,
  ClimateResult,
  ErrorEnvelope,
  HealthResponse,
  OutlookResponse,
  RegionListResponse,
  SegmentationResponse,
  SurveyCreateRequest,
  SurveyListResponse,
  SurveyRecord,
  UploadResponse,
} from '../types/api';

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, '') ?? '';

export function buildApiUrl(path: string): string {
  if (path.startsWith('http://') || path.startsWith('https://')) {
    return path;
  }
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${API_BASE}${normalized}`;
}

let currentAuthToken: string | null = null;
const unauthorizedListeners = new Set<() => void>();

export function getAuthToken(): string | null {
  return currentAuthToken;
}

export function setAuthToken(token: string | null): void {
  currentAuthToken = token && token.trim() ? token.trim() : null;
}

export function clearAuthToken(): void {
  currentAuthToken = null;
}

export function onUnauthorized(listener: () => void): () => void {
  unauthorizedListeners.add(listener);
  return () => {
    unauthorizedListeners.delete(listener);
  };
}

function notifyUnauthorized(): void {
  currentAuthToken = null;
  for (const listener of unauthorizedListeners) {
    try {
      listener();
    } catch {
      // Ignore listener errors so remaining listeners still run.
    }
  }
}

export function getAuthHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  if (currentAuthToken && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${currentAuthToken}`);
  }
  return headers;
}

function isAuthEntryEndpoint(url: string): boolean {
  try {
    const base = typeof window !== 'undefined' ? window.location.origin : 'http://localhost';
    const parsed = new URL(url, base);
    return (
      parsed.pathname.endsWith('/api/v1/auth/login') ||
      parsed.pathname.endsWith('/api/v1/auth/register')
    );
  } catch {
    return url.includes('/api/v1/auth/login') || url.includes('/api/v1/auth/register');
  }
}

export function isProtectedApiUrl(url: string): boolean {
  if (!url) return false;
  if (url.startsWith('data:') || url.startsWith('blob:')) return false;
  if (url.startsWith('/api/')) return true;
  if (API_BASE && url.startsWith(`${API_BASE}/api/`)) return true;
  if (url.startsWith('http://') || url.startsWith('https://')) {
    try {
      const base = typeof window !== 'undefined' ? window.location.origin : 'http://localhost';
      const parsed = new URL(url, base);
      if (API_BASE) {
        const apiOrigin = new URL(API_BASE, base).origin;
        return parsed.origin === apiOrigin && parsed.pathname.startsWith('/api/');
      }
      return (
        typeof window !== 'undefined' &&
        parsed.origin === window.location.origin &&
        parsed.pathname.startsWith('/api/')
      );
    } catch {
      return false;
    }
  }
  return false;
}

export async function authFetch(
  input: string,
  init?: RequestInit & { skipUnauthorizedHandler?: boolean },
): Promise<Response> {
  const { skipUnauthorizedHandler, ...fetchInit } = init ?? {};
  const headers = getAuthHeaders(fetchInit.headers);
  const res = await fetch(input, { ...fetchInit, headers });
  if (res.status === 401 && !skipUnauthorizedHandler && !isAuthEntryEndpoint(input)) {
    notifyUnauthorized();
  }
  return res;
}

export class ApiError extends Error {
  status: number;
  code: string;
  field: string | null;
  requestId: string;

  constructor(params: {
    status: number;
    code: string;
    message: string;
    field?: string | null;
    requestId?: string;
  }) {
    super(params.message);
    this.name = 'ApiError';
    this.status = params.status;
    this.code = params.code;
    this.field = params.field ?? null;
    this.requestId = params.requestId ?? 'unavailable';
  }
}

export async function parseApiError(response: Response): Promise<ApiError> {
  const headerReqId = response.headers.get('X-Request-ID') ?? 'unavailable';
  let rawText = '';
  try {
    rawText = await response.text();
    if (rawText) {
      const parsed = JSON.parse(rawText) as Partial<ErrorEnvelope>;
      if (parsed && parsed.error && typeof parsed.error.message === 'string') {
        return new ApiError({
          status: response.status,
          code: parsed.error.code || `HTTP_${response.status}`,
          message: parsed.error.message,
          field: parsed.error.field ?? null,
          requestId: parsed.error.requestId || headerReqId,
        });
      }
    }
  } catch {
    // Non-JSON error response; fall back to status text below.
  }

  return new ApiError({
    status: response.status,
    code: `HTTP_${response.status}`,
    message: response.statusText || `Request failed with HTTP ${response.status}.`,
    field: null,
    requestId: headerReqId,
  });
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await authFetch(buildApiUrl(path), init);
  if (!res.ok) {
    throw await parseApiError(res);
  }
  return (await res.json()) as T;
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/v1/health', { signal });
}

export function fetchCapabilities(signal?: AbortSignal): Promise<CapabilitiesResponse> {
  return requestJson<CapabilitiesResponse>('/api/v1/capabilities', { signal });
}

export function fetchRegions(signal?: AbortSignal): Promise<RegionListResponse> {
  return requestJson<RegionListResponse>('/api/v1/regions', { signal });
}

export function fetchRegionClimate(
  regionId: string,
  opts: { days?: number; asOf?: string | null; signal?: AbortSignal } = {},
): Promise<ClimateResult> {
  const params = new URLSearchParams();
  if (opts.days !== undefined) params.set('days', String(opts.days));
  if (opts.asOf) params.set('as_of', opts.asOf);
  const qs = params.toString();
  return requestJson<ClimateResult>(
    `/api/v1/regions/${encodeURIComponent(regionId)}/climate${qs ? `?${qs}` : ''}`,
    { signal: opts.signal },
  );
}

export function refreshRegionClimate(
  regionId: string,
  opts: { days?: number; signal?: AbortSignal } = {},
): Promise<ClimateResult> {
  const params = new URLSearchParams();
  if (opts.days !== undefined) params.set('days', String(opts.days));
  const qs = params.toString();
  return requestJson<ClimateResult>(
    `/api/v1/regions/${encodeURIComponent(regionId)}/refresh${qs ? `?${qs}` : ''}`,
    {
      method: 'POST',
      signal: opts.signal,
    },
  );
}

export function getOutlook(signal?: AbortSignal): Promise<OutlookResponse> {
  return requestJson<OutlookResponse>('/api/v1/outlook', { signal });
}

export function refreshOutlook(signal?: AbortSignal): Promise<OutlookResponse> {
  return requestJson<OutlookResponse>('/api/v1/outlook/refresh', {
    method: 'POST',
    signal,
  });
}

export function uploadImage(file: File, signal?: AbortSignal): Promise<UploadResponse> {
  const form = new FormData();
  form.append('image', file);
  return requestJson<UploadResponse>('/api/v1/uploads', {
    method: 'POST',
    body: form,
    signal,
  });
}

export function segmentUpload(
  uploadId: string,
  signal?: AbortSignal,
): Promise<SegmentationResponse> {
  return requestJson<SegmentationResponse>(
    `/api/v1/uploads/${encodeURIComponent(uploadId)}/segment`,
    {
      method: 'POST',
      signal,
    },
  );
}

export function createSurvey(
  payload: SurveyCreateRequest,
  idempotencyKey: string,
  signal?: AbortSignal,
): Promise<SurveyRecord> {
  return requestJson<SurveyRecord>('/api/v1/surveys', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Idempotency-Key': idempotencyKey,
    },
    body: JSON.stringify(payload),
    signal,
  });
}

export function fetchSurveys(
  opts: {
    limit?: number;
    offset?: number;
    region?: string | null;
    status?: string | null;
    signal?: AbortSignal;
  } = {},
): Promise<SurveyListResponse> {
  const params = new URLSearchParams();
  if (opts.limit !== undefined) params.set('limit', String(opts.limit));
  if (opts.offset !== undefined) params.set('offset', String(opts.offset));
  if (opts.region) params.set('region', opts.region);
  if (opts.status) params.set('status', opts.status);
  const qs = params.toString();
  return requestJson<SurveyListResponse>(`/api/v1/surveys${qs ? `?${qs}` : ''}`, {
    signal: opts.signal,
  });
}

export function fetchSurveyById(surveyId: string, signal?: AbortSignal): Promise<SurveyRecord> {
  return requestJson<SurveyRecord>(`/api/v1/surveys/${encodeURIComponent(surveyId)}`, {
    signal,
  });
}

export function getSurveyReportPdfUrl(surveyId: string): string {
  return buildApiUrl(`/api/v1/surveys/${encodeURIComponent(surveyId)}/report.pdf`);
}

export async function downloadSurveyReportPdf(
  surveyId: string,
  signal?: AbortSignal,
): Promise<Blob> {
  const url = getSurveyReportPdfUrl(surveyId);
  const res = await authFetch(url, { signal });
  if (!res.ok) {
    throw await parseApiError(res);
  }
  const blob = await res.blob();
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = objectUrl;
  link.download = `reefguard-survey-${surveyId.slice(0, 8)}.pdf`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  return blob;
}
