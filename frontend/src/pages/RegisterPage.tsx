import React, { useState } from 'react';
import { Link, Navigate, useNavigate } from 'react-router-dom';
import { Eye, EyeOff, Info, Loader2, UserPlus, Waves } from 'lucide-react';
import { ErrorAlert } from '../components/ErrorAlert';
import { useAuth } from '../context/AuthContext';
import { ApiError } from '../lib/api';

export function RegisterPage() {
  const { isAuthenticated, register } = useAuth();
  const navigate = useNavigate();

  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirmPassword, setShowConfirmPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<ApiError | Error | string | null>(null);

  if (isAuthenticated) {
    return <Navigate to="/" replace />;
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (submitting) return;

    if (!fullName.trim()) {
      setError('Full name is required.');
      return;
    }
    if (!email.trim()) {
      setError('Email address is required.');
      return;
    }
    if (password.length < 8) {
      setError('Password must be at least 8 characters long.');
      return;
    }
    if (password !== confirmPassword) {
      setError('Passwords do not match.');
      return;
    }

    setSubmitting(true);
    setError(null);
    try {
      await register(fullName, email, password);
      navigate('/', { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err : new Error('Registration failed.'));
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
              Create a Researcher Account
            </h1>
            <p className="mt-0.5 max-w-[72ch] text-sm text-[var(--rg-secondary,#526879)]">
              Register for ReefGuard AI survey isolation and NOAA analysis
            </p>
          </div>
        </div>

        <div className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-6">
          <div className="mb-4 flex items-start gap-2 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3 text-xs text-[var(--rg-secondary,#526879)]">
            <Info
              className="mt-0.5 h-4 w-4 shrink-0 text-[var(--rg-primary-ink,#066D70)]"
              aria-hidden="true"
            />
            <span className="max-w-[72ch]">
              Open registration creates a{' '}
              <strong className="text-[var(--rg-text,#172D3B)]">researcher</strong> account. Your
              uploads, surveys, and PDF reports remain isolated to your account unless elevated by
              an administrator.
            </span>
          </div>

          {error && (
            <div className="mb-4">
              <ErrorAlert title="Registration failed" error={error} />
            </div>
          )}

          <form onSubmit={(e) => void handleSubmit(e)} className="space-y-4" noValidate>
            <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
              <span>Full name</span>
              <input
                type="text"
                autoComplete="name"
                required
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                placeholder="Dr. A. Marine Researcher"
                className="mt-1 block min-h-[44px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-3 py-2 text-sm text-[var(--rg-text,#172D3B)] placeholder:text-[var(--rg-placeholder,#596E7F)] focus:border-[var(--rg-primary-ink,#066D70)] focus:outline-none"
              />
            </label>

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
                htmlFor="register-password-input"
                className="block text-xs font-medium text-[var(--rg-secondary,#526879)]"
              >
                Password (minimum 8 characters)
              </label>
              <div className="relative mt-1">
                <input
                  id="register-password-input"
                  type={showPassword ? 'text' : 'password'}
                  autoComplete="new-password"
                  required
                  minLength={8}
                  maxLength={128}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="At least 8 characters"
                  className="block min-h-[44px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] py-2 pl-3 pr-11 text-sm text-[var(--rg-text,#172D3B)] placeholder:text-[var(--rg-placeholder,#596E7F)] focus:border-[var(--rg-primary-ink,#066D70)] focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((prev) => !prev)}
                  aria-label={showPassword ? 'Hide primary secret' : 'Show primary secret'}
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

            <div>
              <label
                htmlFor="register-confirm-password-input"
                className="block text-xs font-medium text-[var(--rg-secondary,#526879)]"
              >
                Confirm password
              </label>
              <div className="relative mt-1">
                <input
                  id="register-confirm-password-input"
                  type={showConfirmPassword ? 'text' : 'password'}
                  autoComplete="new-password"
                  required
                  minLength={8}
                  maxLength={128}
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="Re-enter your password"
                  className="block min-h-[44px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] py-2 pl-3 pr-11 text-sm text-[var(--rg-text,#172D3B)] placeholder:text-[var(--rg-placeholder,#596E7F)] focus:border-[var(--rg-primary-ink,#066D70)] focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => setShowConfirmPassword((prev) => !prev)}
                  aria-label={
                    showConfirmPassword ? 'Hide confirmation secret' : 'Show confirmation secret'
                  }
                  aria-pressed={showConfirmPassword}
                  className="absolute right-1 top-1/2 inline-flex min-h-[36px] min-w-[36px] -translate-y-1/2 items-center justify-center rounded text-[var(--rg-secondary,#526879)] hover:bg-[var(--rg-bg,#F4F7FA)] hover:text-[var(--rg-text,#172D3B)]"
                >
                  {showConfirmPassword ? (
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
                  Creating account…
                </>
              ) : (
                <>
                  <UserPlus className="h-4 w-4" aria-hidden="true" />
                  Create researcher account
                </>
              )}
            </button>
          </form>

          <div className="mt-5 border-t border-[var(--rg-border,#DCE5EB)] pt-4 text-center text-xs text-[var(--rg-secondary,#526879)]">
            Already have an account?{' '}
            <Link
              to="/login"
              className="inline-flex min-h-[24px] items-center font-semibold text-[var(--rg-primary-ink,#066D70)] hover:text-[var(--rg-primary-hover,#05585B)] hover:underline"
            >
              Sign in
            </Link>
          </div>
        </div>
      </div>
    </div>
  );
}
