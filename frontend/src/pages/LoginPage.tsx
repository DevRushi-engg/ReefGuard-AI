import React, { useState } from 'react';
import { Link, Navigate, useLocation, useNavigate } from 'react-router-dom';
import { Loader2, LogIn, Waves } from 'lucide-react';
import { ErrorAlert } from '../components/ErrorAlert';
import { useAuth } from '../context/AuthContext';
import { ApiError } from '../lib/api';

interface LocationState {
  from?: {
    pathname?: string;
    search?: string;
  };
}

export function LoginPage() {
  const { isAuthenticated, login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const state = location.state as LocationState | null;
  const redirectTarget =
    state?.from?.pathname && state.from.pathname !== '/login'
      ? `${state.from.pathname}${state.from.search ?? ''}`
      : '/';

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<ApiError | Error | string | null>(null);

  if (isAuthenticated) {
    return <Navigate to={redirectTarget} replace />;
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (submitting) return;
    if (!email.trim() || !password) {
      setError('Please enter both your email address and password.');
      return;
    }

    setSubmitting(true);
    setError(null);
    try {
      await login(email, password);
      navigate(redirectTarget, { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err : new Error('Sign in failed.'));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex min-h-screen flex-col justify-center bg-[var(--rg-bg)] px-4 py-12 text-[var(--rg-ink)]">
      <div className="mx-auto w-full max-w-md space-y-6">
        <div className="flex flex-col items-center text-center">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-[var(--rg-accent)] text-white">
            <Waves className="h-6 w-6" aria-hidden="true" />
          </div>
          <h1 className="mt-3 text-2xl font-semibold tracking-tight text-[var(--rg-ink)]">
            Sign in to ReefGuard AI
          </h1>
          <p className="mt-1 text-sm text-[var(--rg-muted)]">
            Experimental marine decision-support console
          </p>
        </div>

        <div className="rounded-xl border border-[var(--rg-border)] bg-[var(--rg-surface)] p-6">
          {error && (
            <div className="mb-4">
              <ErrorAlert title="Authentication failed" error={error} />
            </div>
          )}

          <form onSubmit={(e) => void handleSubmit(e)} className="space-y-4" noValidate>
            <label className="block text-xs font-medium text-[#526879]">
              <span>Email address</span>
              <input
                type="email"
                autoComplete="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="researcher@example.org"
                className="mt-1 block min-h-[44px] w-full rounded-md border border-[var(--rg-border)] bg-[var(--rg-surface)] px-3 py-2 text-sm text-[var(--rg-ink)] focus:border-[var(--rg-accent)] focus:outline-none"
              />
            </label>

            <label className="block text-xs font-medium text-[#526879]">
              <span>Password</span>
              <input
                type="password"
                autoComplete="current-password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Enter your password"
                className="mt-1 block min-h-[44px] w-full rounded-md border border-[var(--rg-border)] bg-[var(--rg-surface)] px-3 py-2 text-sm text-[var(--rg-ink)] focus:border-[var(--rg-accent)] focus:outline-none"
              />
            </label>

            <button
              type="submit"
              disabled={submitting}
              className="inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-md bg-[var(--rg-accent)] px-4 py-2.5 text-sm font-medium text-white hover:bg-[var(--rg-accent-hover)] disabled:cursor-not-allowed disabled:opacity-60"
            >
              {submitting ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  Signing in…
                </>
              ) : (
                <>
                  <LogIn className="h-4 w-4" aria-hidden="true" />
                  Sign in
                </>
              )}
            </button>
          </form>

          <div className="mt-5 border-t border-[#DCE5EB] pt-4 text-center text-xs text-[#526879]">
            Need a researcher account?{' '}
            <Link to="/register" className="font-semibold text-[#087F83] hover:underline">
              Create an account
            </Link>
          </div>
        </div>
      </div>
    </div>
  );
}
