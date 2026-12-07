import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  ApiError,
  authFetch,
  clearAuthToken,
  getAuthHeaders,
  onUnauthorized,
  parseApiError,
  setAuthToken,
} from './api';

describe('parseApiError', () => {
  it('parses structured backend ErrorEnvelope with requestId and field', async () => {
    const response = new Response(
      JSON.stringify({
        error: {
          code: 'HARD_CORAL_CONFIRMATION_REQUIRED',
          message: 'Explicit user confirmation that the ROI contains hard coral is required.',
          field: 'hardCoralConfirmed',
          requestId: 'req-1234-abcd',
        },
      }),
      {
        status: 422,
        headers: {
          'Content-Type': 'application/json',
          'X-Request-ID': 'req-1234-abcd',
        },
      },
    );

    const parsed = await parseApiError(response);
    expect(parsed).toBeInstanceOf(ApiError);
    expect(parsed.status).toBe(422);
    expect(parsed.code).toBe('HARD_CORAL_CONFIRMATION_REQUIRED');
    expect(parsed.field).toBe('hardCoralConfirmed');
    expect(parsed.requestId).toBe('req-1234-abcd');
    expect(parsed.message).toContain('Explicit user confirmation');
  });

  it('falls back cleanly on non-JSON error responses', async () => {
    const response = new Response('Bad Gateway', {
      status: 502,
      statusText: 'Bad Gateway',
      headers: { 'X-Request-ID': 'proxy-req-99' },
    });

    const parsed = await parseApiError(response);
    expect(parsed.status).toBe(502);
    expect(parsed.code).toBe('HTTP_502');
    expect(parsed.requestId).toBe('proxy-req-99');
  });
});

describe('authFetch and Bearer token headers', () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    clearAuthToken();
  });

  afterEach(() => {
    clearAuthToken();
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it('attaches Authorization: Bearer header when token is set', async () => {
    setAuthToken('jwt-token-abc');
    const headers = getAuthHeaders({ 'X-Custom': '1' });
    expect(headers.get('Authorization')).toBe('Bearer jwt-token-abc');
    expect(headers.get('X-Custom')).toBe('1');

    const mockFetch = vi.fn().mockResolvedValue(new Response('{}', { status: 200 }));
    globalThis.fetch = mockFetch as unknown as typeof fetch;

    await authFetch('/api/v1/surveys');
    expect(mockFetch).toHaveBeenCalledTimes(1);
    const passedHeaders = mockFetch.mock.calls[0][1]?.headers as Headers;
    expect(passedHeaders.get('Authorization')).toBe('Bearer jwt-token-abc');
  });

  it('triggers onUnauthorized and clears token on 401 for protected endpoints, but not /auth/login', async () => {
    const listener = vi.fn();
    const unsub = onUnauthorized(listener);

    const mockFetch = vi.fn().mockResolvedValue(new Response('{}', { status: 401 }));
    globalThis.fetch = mockFetch as unknown as typeof fetch;

    setAuthToken('jwt-token-abc');
    await authFetch('/api/v1/auth/login', { method: 'POST' });
    expect(listener).not.toHaveBeenCalled();

    await authFetch('/api/v1/surveys');
    expect(listener).toHaveBeenCalledTimes(1);
    expect(getAuthHeaders().get('Authorization')).toBeNull();

    unsub();
  });
});
