import { describe, expect, it } from 'vitest';
import { ApiError, parseApiError } from './api';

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
