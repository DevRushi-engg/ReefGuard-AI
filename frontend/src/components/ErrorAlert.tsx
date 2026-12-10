import { AlertCircle, RefreshCw } from 'lucide-react';
import { ApiError } from '../lib/api';

interface ErrorAlertProps {
  title?: string;
  error: ApiError | Error | string;
  onRetry?: () => void;
  retryLabel?: string;
}

export function ErrorAlert({
  title = 'Request failed',
  error,
  onRetry,
  retryLabel = 'Retry',
}: ErrorAlertProps) {
  const isApi = error instanceof ApiError;
  const message = typeof error === 'string' ? error : error.message;
  const code = isApi ? error.code : null;
  const requestId = isApi ? error.requestId : null;

  return (
    <div
      role="alert"
      className="rounded-lg border border-red-200 bg-[var(--rg-alert-bg)] p-4 text-[var(--rg-text)]"
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="flex items-start gap-2.5">
          <AlertCircle
            className="mt-0.5 h-5 w-5 shrink-0 text-[var(--rg-alert)]"
            aria-hidden="true"
          />
          <div className="space-y-1 text-sm">
            <p className="font-semibold text-[var(--rg-alert)]">{title}</p>
            <p className="max-w-[72ch] text-[var(--rg-text)]">{message}</p>
            {(code || requestId) && (
              <p className="font-mono text-xs text-[var(--rg-secondary)] tabular-nums">
                {code ? `Code: ${code}` : ''}
                {code && requestId ? ' · ' : ''}
                {requestId ? `Request ID: ${requestId}` : ''}
              </p>
            )}
          </div>
        </div>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="inline-flex min-h-[36px] shrink-0 items-center gap-1.5 rounded-md border border-red-300 bg-[var(--rg-panel)] px-3 py-1.5 text-xs font-medium text-[var(--rg-alert)] hover:bg-red-50"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            {retryLabel}
          </button>
        )}
      </div>
    </div>
  );
}
