import { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { ArrowLeft } from 'lucide-react';
import { ErrorAlert } from '../components/ErrorAlert';
import { SurveyResultView } from '../components/SurveyResultView';
import { ApiError, fetchSurveyById } from '../lib/api';
import type { SurveyRecord } from '../types/api';

export function SurveyDetailPage() {
  const { id } = useParams<{ id: string }>();
  const [survey, setSurvey] = useState<SurveyRecord | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [reloadTick, setReloadTick] = useState(0);

  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    fetchSurveyById(id, controller.signal)
      .then((res) => setSurvey(res))
      .catch((err) => {
        if ((err as Error).name === 'AbortError') return;
        setError(err instanceof Error ? err : new Error('Failed to load survey record.'));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [id, reloadTick]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <Link
            to="/history"
            className="inline-flex min-h-[24px] items-center gap-1.5 text-xs font-medium text-[var(--rg-primary-ink,#066D70)] hover:text-[var(--rg-primary-hover,#05585B)] hover:underline print:hidden"
          >
            <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
            Back to survey records
          </Link>
          <h1 className="mt-1 text-2xl font-semibold text-[var(--rg-text,#172D3B)]">
            Immutable Survey Detail
          </h1>
        </div>
      </div>

      {error && (
        <ErrorAlert
          title="Could not load survey record"
          error={error}
          onRetry={() => setReloadTick((t) => t + 1)}
        />
      )}

      {loading && (
        <div className="space-y-4">
          <div className="h-28 animate-pulse rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)]" />
          <div className="h-80 animate-pulse rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)]" />
        </div>
      )}

      {!loading && survey && <SurveyResultView survey={survey} showPermalink={false} />}
    </div>
  );
}
