import React, { useState } from 'react';
import { Link, Navigate, useLocation, useNavigate } from 'react-router-dom';
import { Eye, EyeOff, Loader2, LogIn, Waves } from 'lucide-react';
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
  const [showPassword, setShowPassword] = useState(false);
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
    <div className="flex min-h-screen flex-col justify-center bg-[var(--rg-bg,#F4F7FA)] px-4 py-12 text-[var(--rg-text,#172D3B)]">
      <div className="mx-auto w-full max-w-md space-y-6">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[var(--rg-primary,#087F83)] text-white">
            <Waves className="h-5 w-5" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <h1 className="text-2xl font-semibold tracking-tight text-[var(--rg-text,#172D3B)]">
              Sign in to ReefGuard AI
            </h1>
            <p className="mt-0.5 max-w-[72ch] text-sm text-[var(--rg-secondary,#526879)]">
              Experimental marine decision-support console
            </p>
          </div>
        </div>

        <div className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-6">
          {error && (
            <div className="mb-4">
              <ErrorAlert title="Authentication failed" error={error} />
            </div>
          )}

          <form onSubmit={(e) => void handleSubmit(e)} className="space-y-4" noValidate>
            <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
              <span>Email address</span>
              <input
                type="email"
                autoComplete="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="researcher@example.org"
                className="mt-1 block min-h-[44px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-3 py-2 text-sm text-[var(--rg-text,#172D3B)] placeholder:text-[var(--rg-placeholder,#596E7F)] focus:border-[var(--rg-primary-ink,#066D70)] focus:outline-none"
              />
            </label>

            <div>
              <label
                htmlFor="login-password-input"
                className="block text-xs font-medium text-[var(--rg-secondary,#526879)]"
              >
                Password
              </label>
              <div className="relative mt-1">
                <input
                  id="login-password-input"
                  type={showPassword ? 'text' : 'password'}
                  autoComplete="current-password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter your password"
                  className="block min-h-[44px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] py-2 pl-3 pr-11 text-sm text-[var(--rg-text,#172D3B)] placeholder:text-[var(--rg-placeholder,#596E7F)] focus:border-[var(--rg-primary-ink,#066D70)] focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((prev) => !prev)}
                  aria-label={showPassword ? 'Hide sign-in secret' : 'Show sign-in secret'}
                  aria-pressed={showPassword}
                  className="absolute right-1 top-1/2 inline-flex min-h-[36px] min-w-[36px] -translate-y-1/2 items-center justify-center rounded text-[var(--rg-secondary,#526879)] hover:bg-[var(--rg-bg,#F4F7FA)] hover:text-[var(--rg-text,#172D3B)]"
                >
                  {showPassword ? (
                    <EyeOff className="h-4 w-4" aria-hidden="true" />
                  ) : (
                    <Eye className="h-4 w-4" aria-hidden="true" />
                  )}
                </button>
              </div>
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-md bg-[var(--rg-primary-ink,#066D70)] px-4 py-2.5 text-sm font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)] disabled:cursor-not-allowed disabled:opacity-60"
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

          <div className="mt-5 border-t border-[var(--rg-border,#DCE5EB)] pt-4 text-center text-xs text-[var(--rg-secondary,#526879)]">
            Need a researcher account?{' '}
            <Link
              to="/register"
              className="inline-flex min-h-[24px] items-center font-semibold text-[var(--rg-primary-ink,#066D70)] hover:text-[var(--rg-primary-hover,#05585B)] hover:underline"
            >
              Create an account
            </Link>
          </div>
        </div>
      </div>
    </div>
  );
}
