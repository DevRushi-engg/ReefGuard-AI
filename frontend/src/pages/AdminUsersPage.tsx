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
            <Users className="h-6 w-6 text-[#087F83]" aria-hidden="true" />
            <h1 className="text-2xl font-semibold text-[#172D3B]">User &amp; Role Management</h1>
          </div>
          <p className="mt-1 text-sm text-[#526879]">
            Administrator directory for promoting researchers or managing access roles. Self-demotion
            is disabled to prevent locking out administration.
          </p>
        </div>

        <button
          type="button"
          onClick={() => setReloadTick((t) => t + 1)}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-md border border-[#DCE5EB] bg-white px-3 py-2 text-sm font-medium text-[#172D3B] hover:bg-[#F4F7FA] disabled:opacity-60"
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

      <section className="min-w-0 rounded-xl border border-[#DCE5EB] bg-white p-4 sm:p-5">
        <div className="mb-3 flex items-center justify-between text-xs text-[#526879] tabular-nums">
          <span>Total accounts: {total}</span>
          <span>Signed in as {currentUser?.email}</span>
        </div>

        {loading ? (
          <div className="space-y-2 py-4">
            <div className="h-10 animate-pulse rounded bg-[#F4F7FA]" />
            <div className="h-10 animate-pulse rounded bg-[#F4F7FA]" />
          </div>
        ) : users.length === 0 ? (
          <p className="py-6 text-center text-sm text-[#526879]">No user accounts found.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-[#DCE5EB] text-left text-xs">
              <thead className="bg-[#F4F7FA] text-[#526879]">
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
              <tbody className="divide-y divide-[#DCE5EB]">
                {users.map((u) => {
                  const isSelf = currentUser?.id === u.id;
                  const isAdminRole = u.role === 'administrator';
                  const isBusy = updatingUserId === u.id;
                  return (
                    <tr key={u.id} className="hover:bg-[#F4F7FA]">
                      <td className="px-3 py-2.5 font-medium text-[#172D3B]">
                        {u.fullName}
                        {isSelf && (
                          <span className="ml-1.5 rounded bg-[#F4F7FA] px-1.5 py-0.5 text-[10px] font-medium text-[#526879]">
                            You
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[#526879]">{u.email}</td>
                      <td className="px-3 py-2.5">
                        <span
                          className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
                            isAdminRole
                              ? 'border-[#087F83]/30 bg-teal-50 text-[#087F83]'
                              : 'border-[#DCE5EB] bg-[#F4F7FA] text-[#526879]'
                          }`}
                        >
                          {isAdminRole && <Shield className="h-3 w-3" aria-hidden="true" />}
                          {u.role}
                        </span>
                      </td>
                      <td className="px-3 py-2.5">
                        <span
                          className={`inline-flex rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                            u.isActive
                              ? 'border-emerald-200 bg-emerald-50 text-[#16734B]'
                              : 'border-red-200 bg-[#FDF2F2] text-[#AD3737]'
                          }`}
                        >
                          {u.isActive ? 'Active' : 'Inactive'}
                        </span>
                      </td>
                      <td className="px-3 py-2.5 text-[#526879] tabular-nums">
                        {formatUtcTimestamp(u.createdAt)}
                      </td>
                      <td className="px-3 py-2.5 text-right">
                        <button
                          type="button"
                          disabled={isBusy || (isSelf && isAdminRole)}
                          title={
                            isSelf && isAdminRole
                              ? 'Self-demotion is disabled to preserve administrator access'
                              : undefined
                          }
                          onClick={() => void handleToggleRole(u)}
                          className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium disabled:cursor-not-allowed disabled:opacity-50 ${
                            isAdminRole
                              ? 'border-amber-300 bg-[#FDF6EC] text-[#A65B13] hover:bg-amber-100/70'
                              : 'border-[#087F83] bg-white text-[#087F83] hover:bg-teal-50'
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
