import { authFetch, buildApiUrl, parseApiError } from './api';
import type {
  AdminUserListResponse,
  AuthTokenResponse,
  LoginRequest,
  RegisterRequest,
  UserRole,
  UserSummary,
} from '../types/api';

export const AUTH_STORAGE_KEY = 'reefguard_auth_session';

export interface StoredAuthSession {
  accessToken: string;
  expiresAt?: string;
  user: UserSummary;
}

export function loadStoredAuthSession(): StoredAuthSession | null {
  if (typeof window === 'undefined') return null;
  try {
    const raw = window.sessionStorage.getItem(AUTH_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredAuthSession>;
    if (
      !parsed ||
      typeof parsed.accessToken !== 'string' ||
      !parsed.accessToken.trim() ||
      !parsed.user ||
      typeof parsed.user.id !== 'string' ||
      typeof parsed.user.email !== 'string' ||
      (parsed.user.role !== 'researcher' && parsed.user.role !== 'administrator')
    ) {
      window.sessionStorage.removeItem(AUTH_STORAGE_KEY);
      return null;
    }
    return {
      accessToken: parsed.accessToken,
      expiresAt: parsed.expiresAt,
      user: parsed.user,
    };
  } catch {
    return null;
  }
}

export function saveStoredAuthSession(session: StoredAuthSession): void {
  if (typeof window === 'undefined') return;
  try {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, JSON.stringify(session));
  } catch {
    // Ignore storage quota / privacy mode errors cleanly.
  }
}

export function clearStoredAuthSession(): void {
  if (typeof window === 'undefined') return;
  try {
    window.sessionStorage.removeItem(AUTH_STORAGE_KEY);
  } catch {
    // Ignore storage errors.
  }
}

async function requestAuthJson<T>(
  path: string,
  init?: RequestInit & { skipUnauthorizedHandler?: boolean },
): Promise<T> {
  const res = await authFetch(buildApiUrl(path), init);
  if (!res.ok) {
    throw await parseApiError(res);
  }
  return (await res.json()) as T;
}

export function loginUser(
  payload: LoginRequest,
  signal?: AbortSignal,
): Promise<AuthTokenResponse> {
  return requestAuthJson<AuthTokenResponse>('/api/v1/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
    skipUnauthorizedHandler: true,
  });
}

export function registerUser(
  payload: RegisterRequest,
  signal?: AbortSignal,
): Promise<AuthTokenResponse> {
  return requestAuthJson<AuthTokenResponse>('/api/v1/auth/register', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
    skipUnauthorizedHandler: true,
  });
}

export function logoutUser(signal?: AbortSignal): Promise<{ ok: boolean }> {
  return requestAuthJson<{ ok: boolean }>('/api/v1/auth/logout', {
    method: 'POST',
    signal,
    skipUnauthorizedHandler: true,
  });
}

export function fetchCurrentUser(signal?: AbortSignal): Promise<UserSummary> {
  return requestAuthJson<UserSummary>('/api/v1/auth/me', { signal });
}

export function fetchAdminUsers(signal?: AbortSignal): Promise<AdminUserListResponse> {
  return requestAuthJson<AdminUserListResponse>('/api/v1/admin/users', { signal });
}

export function updateAdminUserRole(
  userId: string,
  role: UserRole,
  signal?: AbortSignal,
): Promise<UserSummary> {
  return requestAuthJson<UserSummary>(
    `/api/v1/admin/users/${encodeURIComponent(userId)}/role`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ role }),
      signal,
    },
  );
}
