import React from 'react';
import { Link, Navigate, useLocation } from 'react-router-dom';
import { Loader2, ShieldAlert } from 'lucide-react';
import { useAuth } from '../context/AuthContext';

interface ProtectedRouteProps {
  children: React.ReactNode;
  requireAdmin?: boolean;
}

export function ProtectedRoute({ children, requireAdmin = false }: ProtectedRouteProps) {
  const { isAuthenticated, isAdmin, loading, user } = useAuth();
  const location = useLocation();

  if (loading) {
    return (
      <div
        role="status"
        className="flex min-h-[50vh] items-center justify-center p-6 text-sm text-[var(--rg-secondary)]"
      >
        <div className="flex items-center gap-2.5 rounded-xl border border-[var(--rg-border)] bg-[var(--rg-panel)] px-5 py-3">
          <Loader2 className="h-4 w-4 animate-spin text-[var(--rg-primary)]" aria-hidden="true" />
          <span>Verifying session…</span>
        </div>
      </div>
    );
  }

  if (!isAuthenticated) {
    return <Navigate to="/login" state={{ from: location }} replace />;
  }

  if (requireAdmin && !isAdmin) {
    return (
      <section
        role="alert"
        aria-labelledby="access-denied-heading"
        className="mx-auto max-w-xl rounded-xl border border-red-200 bg-[var(--rg-panel)] p-6"
      >
        <div className="flex items-start gap-3">
          <ShieldAlert
            className="mt-0.5 h-6 w-6 shrink-0 text-[var(--rg-alert)]"
            aria-hidden="true"
          />
          <div className="space-y-2">
            <h1 id="access-denied-heading" className="text-lg font-semibold text-[var(--rg-text)]">
              403 Access Denied
            </h1>
            <p className="max-w-[72ch] text-sm text-[var(--rg-secondary)]">
              This section requires{' '}
              <span className="font-mono font-semibold text-[var(--rg-text)]">administrator</span>{' '}
              privileges. Your current account ({user?.email}) has role{' '}
              <span className="font-mono font-semibold text-[var(--rg-text)]">{user?.role}</span>.
            </p>
            <div className="pt-2">
              <Link
                to="/"
                className="inline-flex min-h-[44px] items-center rounded-md bg-[var(--rg-primary-ink)] px-4 py-2 text-sm font-medium text-white hover:bg-[var(--rg-primary-hover)]"
              >
                Return to Overview
              </Link>
            </div>
          </div>
        </div>
      </section>
    );
  }

  return <>{children}</>;
}
