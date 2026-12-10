import { useEffect, useState } from 'react';
import { Loader2, RefreshCw, Shield, Users } from 'lucide-react';
import { ErrorAlert } from '../components/ErrorAlert';
import { useAuth } from '../context/AuthContext';
import { ApiError } from '../lib/api';
import { fetchAdminUsers, updateAdminUserRole } from '../lib/auth';
import { formatUtcTimestamp } from '../lib/noaa';
import type { UserRole, UserSummary } from '../types/api';

export function AdminUsersPage() {
  const { user: currentUser } = useAuth();
  const [users, setUsers] = useState<UserSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [actionError, setActionError] = useState<ApiError | Error | null>(null);
  const [updatingUserId, setUpdatingUserId] = useState<string | null>(null);
  const [reloadTick, setReloadTick] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    fetchAdminUsers(controller.signal)
      .then((res) => {
        setUsers(res.items);
        setTotal(res.total);
      })
      .catch((err) => {
        if ((err as Error).name === 'AbortError') return;
        setError(err instanceof Error ? err : new Error('Failed to load users.'));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [reloadTick]);

  const handleToggleRole = async (target: UserSummary) => {
    if (updatingUserId) return;
    const nextRole: UserRole = target.role === 'administrator' ? 'researcher' : 'administrator';
    setUpdatingUserId(target.id);
    setActionError(null);
    try {
      const updated = await updateAdminUserRole(target.id, nextRole);
      setUsers((prev) => prev.map((u) => (u.id === updated.id ? updated : u)));
    } catch (err) {
      setActionError(err instanceof Error ? err : new Error('Role update failed.'));
    } finally {
      setUpdatingUserId(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Users className="h-6 w-6 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
            <h1 className="text-2xl font-semibold text-[var(--rg-text,#172D3B)]">
              User &amp; Role Management
            </h1>
          </div>
          <p className="mt-1 max-w-[72ch] text-sm text-[var(--rg-secondary,#526879)]">
            Administrator directory for promoting researchers or managing access roles. Self-demotion
            is disabled to prevent locking out administration.
          </p>
        </div>

        <button
          type="button"
          onClick={() => setReloadTick((t) => t + 1)}
          disabled={loading}
          className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-3 py-2 text-sm font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-bg,#F4F7FA)] disabled:opacity-60"
        >
          <RefreshCw className="h-4 w-4" aria-hidden="true" />
          Refresh users
        </button>
      </div>

      {error && (
        <ErrorAlert
          title="Could not load user directory"
          error={error}
          onRetry={() => setReloadTick((t) => t + 1)}
        />
      )}

      {actionError && <ErrorAlert title="Role update failed" error={actionError} />}

      <section className="min-w-0 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
          <span>Total accounts: {total}</span>
          <span className="truncate">Signed in as {currentUser?.email}</span>
        </div>

        {loading ? (
          <div className="space-y-2 py-4">
            <div className="h-10 animate-pulse rounded bg-[var(--rg-bg,#F4F7FA)]" />
            <div className="h-10 animate-pulse rounded bg-[var(--rg-bg,#F4F7FA)]" />
          </div>
        ) : users.length === 0 ? (
          <p className="py-6 text-center text-sm text-[var(--rg-secondary,#526879)]">
            No user accounts found.
          </p>
        ) : (
          <div className="md:overflow-x-auto">
            <table className="w-full text-left text-xs md:min-w-full md:divide-y md:divide-[var(--rg-border,#DCE5EB)]">
              <thead className="hidden bg-[var(--rg-bg,#F4F7FA)] text-[var(--rg-secondary,#526879)] md:table-header-group">
                <tr>
                  <th scope="col" className="px-3 py-2.5 font-semibold">
                    Name
                  </th>
                  <th scope="col" className="px-3 py-2.5 font-semibold">
                    Email
                  </th>
                  <th scope="col" className="px-3 py-2.5 font-semibold">
                    Role
                  </th>
                  <th scope="col" className="px-3 py-2.5 font-semibold">
                    Status
                  </th>
                  <th scope="col" className="px-3 py-2.5 font-semibold">
                    Created (UTC)
                  </th>
                  <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                    Actions
                  </th>
                </tr>
              </thead>
              <tbody className="block divide-y divide-[var(--rg-border,#DCE5EB)] md:table-row-group">
                {users.map((u) => {
                  const isSelf = currentUser?.id === u.id;
                  const isAdminRole = u.role === 'administrator';
                  const isBusy = updatingUserId === u.id;
                  return (
                    <tr
                      key={u.id}
                      className="block space-y-2.5 py-4 first:pt-2 last:pb-2 md:table-row md:space-y-0 md:py-0 md:hover:bg-[var(--rg-bg,#F4F7FA)]"
                    >
                      <td className="block font-medium text-[var(--rg-text,#172D3B)] md:table-cell md:px-3 md:py-2.5">
                        <span className="inline-flex flex-wrap items-center gap-1.5">
                          <span>{u.fullName}</span>
                          {isSelf && (
                            <span className="rounded bg-[var(--rg-surface-muted,#EDF2F6)] px-1.5 py-0.5 text-xs font-medium text-[var(--rg-secondary,#526879)]">
                              You
                            </span>
                          )}
                        </span>
                      </td>
                      <td className="flex items-center justify-between gap-3 md:table-cell md:px-3 md:py-2.5">
                        <span className="shrink-0 font-medium text-[var(--rg-secondary,#526879)] md:hidden">
                          Email
                        </span>
                        <span className="min-w-0 truncate font-mono text-[var(--rg-secondary,#526879)]">
                          {u.email}
                        </span>
                      </td>
                      <td className="flex items-center justify-between gap-3 md:table-cell md:px-3 md:py-2.5">
                        <span className="shrink-0 font-medium text-[var(--rg-secondary,#526879)] md:hidden">
                          Role
                        </span>
                        <span
                          className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-mono text-xs font-semibold ${
                            isAdminRole
                              ? 'border-[var(--rg-primary,#087F83)]/30 bg-teal-50 text-[var(--rg-primary-ink,#066D70)]'
                              : 'border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-bg,#F4F7FA)] text-[var(--rg-secondary,#526879)]'
                          }`}
                        >
                          {isAdminRole && <Shield className="h-3 w-3" aria-hidden="true" />}
                          {u.role}
                        </span>
                      </td>
                      <td className="flex items-center justify-between gap-3 md:table-cell md:px-3 md:py-2.5">
                        <span className="shrink-0 font-medium text-[var(--rg-secondary,#526879)] md:hidden">
                          Status
                        </span>
                        <span
                          className={`inline-flex rounded-full border px-2 py-0.5 text-xs font-medium ${
                            u.isActive
                              ? 'border-emerald-200 bg-[var(--rg-healthy-bg,#ECFDF5)] text-[var(--rg-healthy,#16734B)]'
                              : 'border-red-200 bg-[var(--rg-alert-bg,#FDF2F2)] text-[var(--rg-alert,#AD3737)]'
                          }`}
                        >
                          {u.isActive ? 'Active' : 'Inactive'}
                        </span>
                      </td>
                      <td className="flex items-center justify-between gap-3 md:table-cell md:px-3 md:py-2.5">
                        <span className="shrink-0 font-medium text-[var(--rg-secondary,#526879)] md:hidden">
                          Created (UTC)
                        </span>
                        <span className="text-[var(--rg-secondary,#526879)] tabular-nums">
                          {formatUtcTimestamp(u.createdAt)}
                        </span>
                      </td>
                      <td className="block pt-1 md:table-cell md:px-3 md:py-2.5 md:pt-2.5 md:text-right">
                        <button
                          type="button"
                          disabled={isBusy || (isSelf && isAdminRole)}
                          title={
                            isSelf && isAdminRole
                              ? 'Self-demotion is disabled to preserve administrator access'
                              : undefined
                          }
                          onClick={() => void handleToggleRole(u)}
                          className={`inline-flex min-h-[36px] w-full items-center justify-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-medium disabled:cursor-not-allowed disabled:opacity-50 md:w-auto ${
                            isAdminRole
                              ? 'border-amber-300 bg-[var(--rg-attention-bg,#FDF6EC)] text-[var(--rg-attention,#A65B13)] hover:bg-amber-100/70'
                              : 'border-[var(--rg-primary,#087F83)] bg-[var(--rg-panel,#FFFFFF)] text-[var(--rg-primary-ink,#066D70)] hover:bg-teal-50'
                          }`}
                        >
                          {isBusy && <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />}
                          {isAdminRole ? 'Demote to researcher' : 'Promote to administrator'}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
