import { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { ChevronLeft, ChevronRight, PlusCircle, Search } from 'lucide-react';
import { AuthorizedImage } from '../components/AuthorizedImage';
import { ErrorAlert } from '../components/ErrorAlert';
import { ClassificationBadge, SurveyStatusBadge } from '../components/StatusBadge';
import { useAppContext } from '../context/AppContext';
import { ApiError, fetchSurveys } from '../lib/api';
import { formatUtcTimestamp } from '../lib/noaa';
import type { SurveyListResponse } from '../types/api';

const PAGE_SIZE = 10;

export function HistoryPage() {
  const { regions } = useAppContext();

  const [regionFilter, setRegionFilter] = useState<string>('');
  const [statusFilter, setStatusFilter] = useState<string>('');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [offset, setOffset] = useState(0);

  const [data, setData] = useState<SurveyListResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [reloadTick, setReloadTick] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    fetchSurveys({
      limit: PAGE_SIZE,
      offset,
      region: regionFilter || null,
      status: statusFilter || null,
      signal: controller.signal,
    })
      .then((res) => {
        setData(res);
      })
      .catch((err) => {
        if ((err as Error).name === 'AbortError') return;
        setError(err instanceof Error ? err : new Error('Failed to load survey history.'));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [offset, regionFilter, statusFilter, reloadTick]);

  const filteredItems = useMemo(() => {
    const items = data?.items ?? [];
    const q = searchQuery.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (item) =>
        item.id.toLowerCase().includes(q) ||
        (item.imageOrigin.label ?? '').toLowerCase().includes(q) ||
        item.notes.toLowerCase().includes(q) ||
        (item.environmentRegionId ?? '').toLowerCase().includes(q),
    );
  }, [data, searchQuery]);

  const total = data?.total ?? 0;
  const pageStart = total === 0 ? 0 : offset + 1;
  const pageEnd = Math.min(total, offset + (data?.items.length ?? 0));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-[var(--rg-text,#172D3B)]">Survey Records</h1>
          <p className="mt-1 max-w-[72ch] text-sm text-[var(--rg-secondary,#526879)]">
            Immutable persisted patch surveys. Opening or refreshing a record reads the stored
            snapshots without rerunning the model.
          </p>
        </div>
        <Link
          to="/analysis/new"
          className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md bg-[var(--rg-primary-ink,#066D70)] px-4 py-2 text-sm font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)]"
        >
          <PlusCircle className="h-4 w-4" aria-hidden="true" />
          New survey
        </Link>
      </div>

      {/* Filters & Search */}
      <div className="flex flex-col gap-3 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:flex-row sm:flex-wrap sm:items-end sm:gap-4">
        <label className="block w-full text-xs font-medium text-[var(--rg-secondary,#526879)] sm:min-w-[220px] sm:flex-1">
          Search current page
          <div className="relative mt-1">
            <Search
              className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--rg-secondary,#526879)]"
              aria-hidden="true"
            />
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="ID, origin label, notes, region…"
              className="block min-h-[36px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] py-1.5 pl-8 pr-3 text-sm text-[var(--rg-text,#172D3B)] placeholder:text-[var(--rg-placeholder,#596E7F)] focus:border-[var(--rg-primary-ink,#066D70)] focus:outline-none"
            />
          </div>
        </label>

        <label className="block w-full text-xs font-medium text-[var(--rg-secondary,#526879)] sm:w-auto">
          Filter by Region
          <select
            value={regionFilter}
            onChange={(e) => {
              setRegionFilter(e.target.value);
              setOffset(0);
            }}
            className="mt-1 block min-h-[36px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-3 py-1.5 text-sm text-[var(--rg-text,#172D3B)] focus:border-[var(--rg-primary-ink,#066D70)] focus:outline-none sm:w-auto"
          >
            <option value="">All regions</option>
            {regions.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name}
              </option>
            ))}
          </select>
        </label>

        <label className="block w-full text-xs font-medium text-[var(--rg-secondary,#526879)] sm:w-auto">
          Filter by Status
          <select
            value={statusFilter}
            onChange={(e) => {
              setStatusFilter(e.target.value);
              setOffset(0);
            }}
            className="mt-1 block min-h-[36px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-3 py-1.5 text-sm text-[var(--rg-text,#172D3B)] focus:border-[var(--rg-primary-ink,#066D70)] focus:outline-none sm:w-auto"
          >
            <option value="">All statuses</option>
            <option value="complete">Complete</option>
            <option value="partial">Partial (no climate)</option>
            <option value="running">Running</option>
            <option value="failed">Failed</option>
          </select>
        </label>
      </div>

      {error && (
        <ErrorAlert
          title="Could not load survey history"
          error={error}
          onRetry={() => setReloadTick((t) => t + 1)}
        />
      )}

      <section className="min-w-0 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5">
        {loading ? (
          <div className="space-y-3 py-4">
            <div className="h-12 animate-pulse rounded bg-[var(--rg-bg,#F4F7FA)]" />
            <div className="h-12 animate-pulse rounded bg-[var(--rg-bg,#F4F7FA)]" />
            <div className="h-12 animate-pulse rounded bg-[var(--rg-bg,#F4F7FA)]" />
          </div>
        ) : !data || filteredItems.length === 0 ? (
          <div className="flex flex-col items-center justify-center rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-10 text-center">
            <p className="text-base font-medium text-[var(--rg-text,#172D3B)]">
              No survey records match.
            </p>
            <p className="mt-1 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
              {regionFilter || statusFilter
                ? 'Try clearing filters or start a new hard-coral patch survey.'
                : 'No surveys have been saved yet.'}
            </p>
            <Link
              to="/analysis/new"
              className="mt-4 inline-flex min-h-[36px] items-center gap-1.5 rounded-md bg-[var(--rg-primary-ink,#066D70)] px-4 py-2 text-sm font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)]"
            >
              <PlusCircle className="h-4 w-4" aria-hidden="true" />
              New survey
            </Link>
          </div>
        ) : (
          <>
            {/* Mobile Record List */}
            <div className="divide-y divide-[var(--rg-border,#DCE5EB)] md:hidden">
              {filteredItems.map((item) => (
                <Link
                  key={item.id}
                  to={`/history/${item.id}`}
                  className="flex min-h-[44px] items-start gap-3 py-3 transition-colors first:pt-1 last:pb-1 hover:bg-[var(--rg-bg,#F4F7FA)]"
                >
                  <AuthorizedImage
                    src={item.image.cropUrl}
                    alt={`Crop thumbnail for survey ${item.id}`}
                    loading="lazy"
                    className="h-14 w-14 shrink-0 rounded bg-[var(--rg-bg,#F4F7FA)] object-cover"
                  />
                  <div className="min-w-0 flex-1 space-y-1 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="inline-flex min-h-[24px] items-center font-mono font-semibold text-[var(--rg-primary-ink,#066D70)]">
                        {item.id.slice(0, 8)}…
                      </span>
                      <SurveyStatusBadge status={item.status} />
                    </div>
                    <ClassificationBadge
                      rawLabel={item.health?.rawLabel}
                      displayLabel={item.health?.displayLabel}
                      reviewRequired={item.health?.reviewRequired}
                    />
                    <div className="truncate text-[var(--rg-secondary,#526879)]">
                      {item.climate?.stationName ?? item.environmentRegionId ?? 'No region'} ·{' '}
                      {formatUtcTimestamp(item.createdAt)}
                    </div>
                  </div>
                </Link>
              ))}
            </div>

            {/* Desktop Table */}
            <div className="hidden overflow-x-auto md:block">
              <table className="min-w-full divide-y divide-[var(--rg-border,#DCE5EB)] text-left text-xs">
                <thead className="bg-[var(--rg-bg,#F4F7FA)] text-[var(--rg-secondary,#526879)]">
                  <tr>
                    <th scope="col" className="px-3 py-2.5 font-semibold">
                      Patch
                    </th>
                    <th scope="col" className="px-3 py-2.5 font-semibold">
                      Survey ID
                    </th>
                    <th scope="col" className="px-3 py-2.5 font-semibold">
                      Created (UTC)
                    </th>
                    <th scope="col" className="px-3 py-2.5 font-semibold">
                      Image Origin
                    </th>
                    <th scope="col" className="px-3 py-2.5 font-semibold">
                      Env. Region
                    </th>
                    <th scope="col" className="px-3 py-2.5 font-semibold">
                      Model Output
                    </th>
                    <th scope="col" className="px-3 py-2.5 font-semibold">
                      Status
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--rg-border,#DCE5EB)]">
                  {filteredItems.map((item) => (
                    <tr key={item.id} className="hover:bg-[var(--rg-bg,#F4F7FA)]">
                      <td className="px-3 py-2.5">
                        <AuthorizedImage
                          src={item.image.cropUrl}
                          alt={`Crop thumbnail for survey ${item.id}`}
                          loading="lazy"
                          className="h-11 w-11 rounded bg-[var(--rg-bg,#F4F7FA)] object-cover"
                        />
                      </td>
                      <td className="px-3 py-2.5 font-mono">
                        <Link
                          to={`/history/${item.id}`}
                          className="inline-flex min-h-[24px] items-center font-semibold text-[var(--rg-primary-ink,#066D70)] hover:text-[var(--rg-primary-hover,#05585B)] hover:underline"
                        >
                          {item.id.slice(0, 8)}…
                        </Link>
                      </td>
                      <td className="px-3 py-2.5 text-[var(--rg-text,#172D3B)] tabular-nums">
                        {formatUtcTimestamp(item.createdAt)}
                      </td>
                      <td className="px-3 py-2.5 text-[var(--rg-secondary,#526879)]">
                        {item.imageOrigin.provenance === 'known'
                          ? item.imageOrigin.label || 'Known site'
                          : 'Unknown'}
                      </td>
                      <td className="px-3 py-2.5 text-[var(--rg-secondary,#526879)]">
                        {item.climate?.stationName ?? item.environmentRegionId ?? 'None'}
                      </td>
                      <td className="px-3 py-2.5">
                        <ClassificationBadge
                          rawLabel={item.health?.rawLabel}
                          displayLabel={item.health?.displayLabel}
                          reviewRequired={item.health?.reviewRequired}
                        />
                      </td>
                      <td className="px-3 py-2.5">
                        <SurveyStatusBadge status={item.status} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[var(--rg-border,#DCE5EB)] pt-3 text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
              <span>
                Showing {pageStart}–{pageEnd} of {total} surveys
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={offset === 0}
                  onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                  className="inline-flex min-h-[36px] items-center gap-1 rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-3 py-1.5 font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-bg,#F4F7FA)] disabled:opacity-50"
                >
                  <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
                  Previous
                </button>
                <button
                  type="button"
                  disabled={offset + PAGE_SIZE >= total}
                  onClick={() => setOffset(offset + PAGE_SIZE)}
                  className="inline-flex min-h-[36px] items-center gap-1 rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-3 py-1.5 font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-bg,#F4F7FA)] disabled:opacity-50"
                >
                  Next
                  <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
