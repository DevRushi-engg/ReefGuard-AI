import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from 'react';
import { ApiError, clearAuthToken, onUnauthorized, setAuthToken } from '../lib/api';
import {
  clearStoredAuthSession,
  fetchCurrentUser,
  loadStoredAuthSession,
  loginUser,
  logoutUser,
  registerUser,
  saveStoredAuthSession,
  type StoredAuthSession,
} from '../lib/auth';
import type { AuthTokenResponse, UserSummary } from '../types/api';

export interface AuthContextValue {
  user: UserSummary | null;
  token: string | null;
  isAuthenticated: boolean;
  isAdmin: boolean;
  loading: boolean;
  login: (email: string, password: string) => Promise<UserSummary>;
  register: (fullName: string, email: string, password: string) => Promise<UserSummary>;
  logout: () => Promise<void>;
  refreshMe: () => Promise<UserSummary | null>;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

interface AuthProviderProps {
  children: React.ReactNode;
  initialSession?: StoredAuthSession | null;
}

export function AuthProvider({ children, initialSession }: AuthProviderProps) {
  const hasExplicitInitial = initialSession !== undefined;

  const [initialResolved] = useState<StoredAuthSession | null>(() => {
    const resolved = hasExplicitInitial ? initialSession : loadStoredAuthSession();
    setAuthToken(resolved?.accessToken ?? null);
    return resolved;
  });

  const [token, setToken] = useState<string | null>(initialResolved?.accessToken ?? null);
  const [user, setUser] = useState<UserSummary | null>(initialResolved?.user ?? null);
  const [loading, setLoading] = useState<boolean>(
    !hasExplicitInitial && Boolean(initialResolved?.accessToken),
  );

  const clearSessionState = useCallback(() => {
    clearAuthToken();
    clearStoredAuthSession();
    setToken(null);
    setUser(null);
    setLoading(false);
  }, []);

  const applyAuthResponse = useCallback((resp: AuthTokenResponse): UserSummary => {
    const session: StoredAuthSession = {
      accessToken: resp.accessToken,
      expiresAt: resp.expiresAt,
      user: resp.user,
    };
    setAuthToken(resp.accessToken);
    saveStoredAuthSession(session);
    setToken(resp.accessToken);
    setUser(resp.user);
    setLoading(false);
    return resp.user;
  }, []);

  useEffect(() => {
    const unsubscribe = onUnauthorized(() => {
      clearSessionState();
    });
    return unsubscribe;
  }, [clearSessionState]);

  const refreshMe = useCallback(async (): Promise<UserSummary | null> => {
    if (!token) {
      setLoading(false);
      return null;
    }
    try {
      const me = await fetchCurrentUser();
      setUser(me);
      saveStoredAuthSession({ accessToken: token, user: me });
      return me;
    } catch (err) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        clearSessionState();
      }
      return null;
    } finally {
      setLoading(false);
    }
  }, [token, clearSessionState]);

  useEffect(() => {
    if (hasExplicitInitial || !initialResolved?.accessToken) {
      return;
    }
    const controller = new AbortController();
    fetchCurrentUser(controller.signal)
      .then((me) => {
        if (controller.signal.aborted) return;
        setUser(me);
        saveStoredAuthSession({
          accessToken: initialResolved.accessToken,
          expiresAt: initialResolved.expiresAt,
          user: me,
        });
      })
      .catch((err) => {
        if ((err as Error).name === 'AbortError') return;
        if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
          clearSessionState();
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });

    return () => controller.abort();
  }, [hasExplicitInitial, initialResolved, clearSessionState]);

  const login = useCallback(
    async (email: string, password: string): Promise<UserSummary> => {
      const resp = await loginUser({ email: email.trim(), password });
      return applyAuthResponse(resp);
    },
    [applyAuthResponse],
  );

  const register = useCallback(
    async (fullName: string, email: string, password: string): Promise<UserSummary> => {
      const resp = await registerUser({
        fullName: fullName.trim(),
        email: email.trim(),
        password,
      });
      return applyAuthResponse(resp);
    },
    [applyAuthResponse],
  );

  const logout = useCallback(async (): Promise<void> => {
    try {
      if (token) {
        await logoutUser();
      }
    } catch {
      // Best-effort server revocation; always clear local state cleanly.
    } finally {
      clearSessionState();
    }
  }, [token, clearSessionState]);

  const value = useMemo<AuthContextValue>(() => {
    const isAuthenticated = Boolean(token && user);
    return {
      user,
      token,
      isAuthenticated,
      isAdmin: isAuthenticated && user?.role === 'administrator',
      loading,
      login,
      register,
      logout,
      refreshMe,
    };
  }, [user, token, loading, login, register, logout, refreshMe]);

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used inside AuthProvider');
  }
  return ctx;
}

export function useOptionalAuth(): AuthContextValue | null {
  return useContext(AuthContext) ?? null;
}
