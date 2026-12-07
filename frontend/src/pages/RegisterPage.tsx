import React, { useState } from 'react';
import { Link, Navigate, useNavigate } from 'react-router-dom';
import { Info, Loader2, UserPlus, Waves } from 'lucide-react';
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
    <div className="flex min-h-screen flex-col justify-center bg-[var(--rg-bg)] px-4 py-12 text-[var(--rg-ink)]">
      <div className="mx-auto w-full max-w-md space-y-6">
        <div className="flex flex-col items-center text-center">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-[var(--rg-accent)] text-white">
            <Waves className="h-6 w-6" aria-hidden="true" />
          </div>
          <h1 className="mt-3 text-2xl font-semibold tracking-tight text-[var(--rg-ink)]">
            Create a Researcher Account
          </h1>
          <p className="mt-1 text-sm text-[var(--rg-muted)]">
            Register for ReefGuard AI survey isolation and NOAA analysis
          </p>
        </div>

        <div className="rounded-xl border border-[var(--rg-border)] bg-[var(--rg-surface)] p-6">
          <div className="mb-4 flex items-start gap-2 rounded-lg border border-[#DCE5EB] bg-[#F4F7FA] p-3 text-xs text-[#526879]">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#087F83]" aria-hidden="true" />
            <span>
              Open registration creates a <strong className="text-[#172D3B]">researcher</strong>{' '}
              account. Your uploads, surveys, and PDF reports remain isolated to your account unless
              elevated by an administrator.
            </span>
          </div>

          {error && (
            <div className="mb-4">
              <ErrorAlert title="Registration failed" error={error} />
            </div>
          )}

          <form onSubmit={(e) => void handleSubmit(e)} className="space-y-4" noValidate>
            <label className="block text-xs font-medium text-[#526879]">
              <span>Full name</span>
              <input
                type="text"
                autoComplete="name"
                required
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                placeholder="Dr. A. Marine Researcher"
                className="mt-1 block w-full rounded-md border border-[#DCE5EB] bg-white px-3 py-2 text-sm text-[#172D3B] focus:border-[#087F83] focus:outline-none"
              />
            </label>

            <label className="block text-xs font-medium text-[#526879]">
              <span>Email address</span>
              <input
                type="email"
                autoComplete="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="researcher@example.org"
                className="mt-1 block w-full rounded-md border border-[#DCE5EB] bg-white px-3 py-2 text-sm text-[#172D3B] focus:border-[#087F83] focus:outline-none"
              />
            </label>

            <label className="block text-xs font-medium text-[#526879]">
              <span>Password (minimum 8 characters)</span>
              <input
                type="password"
                autoComplete="new-password"
                required
                minLength={8}
                maxLength={128}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="At least 8 characters"
                className="mt-1 block w-full rounded-md border border-[#DCE5EB] bg-white px-3 py-2 text-sm text-[#172D3B] focus:border-[#087F83] focus:outline-none"
              />
            </label>

            <label className="block text-xs font-medium text-[#526879]">
              <span>Confirm password</span>
              <input
                type="password"
                autoComplete="new-password"
                required
                minLength={8}
                maxLength={128}
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                placeholder="Re-enter your password"
                className="mt-1 block w-full rounded-md border border-[#DCE5EB] bg-white px-3 py-2 text-sm text-[#172D3B] focus:border-[#087F83] focus:outline-none"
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

          <div className="mt-5 border-t border-[#DCE5EB] pt-4 text-center text-xs text-[#526879]">
            Already have an account?{' '}
            <Link to="/login" className="font-semibold text-[#087F83] hover:underline">
              Sign in
            </Link>
          </div>
        </div>
      </div>
    </div>
  );
}
