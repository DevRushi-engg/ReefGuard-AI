import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AuthorizedImage } from '../components/AuthorizedImage';
import { Layout } from '../components/Layout';
import { ProtectedRoute } from '../components/ProtectedRoute';
import { AppProvider } from '../context/AppContext';
import { AuthProvider } from '../context/AuthContext';
import * as api from '../lib/api';
import { AUTH_STORAGE_KEY } from '../lib/auth';
import * as authApi from '../lib/auth';
import { AdminUsersPage } from '../pages/AdminUsersPage';
import { LoginPage } from '../pages/LoginPage';
import { RegisterPage } from '../pages/RegisterPage';
import { TEST_ADMIN_SESSION, TEST_RESEARCHER_SESSION } from '../test/authHelpers';
import type { UserSummary } from '../types/api';

vi.mock('../lib/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/api')>();
  return {
    ...actual,
    fetchHealth: vi.fn(),
    fetchCapabilities: vi.fn(),
    fetchRegions: vi.fn(),
  };
});

vi.mock('../lib/auth', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/auth')>();
  return {
    ...actual,
    loginUser: vi.fn(),
    registerUser: vi.fn(),
    logoutUser: vi.fn(),
    fetchCurrentUser: vi.fn(),
    fetchAdminUsers: vi.fn(),
    updateAdminUserRole: vi.fn(),
  };
});

function renderAuthApp(
  initialEntries: string[],
  initialSession: authApi.StoredAuthSession | null = null,
) {
  return render(
    <MemoryRouter initialEntries={initialEntries}>
      <AuthProvider initialSession={initialSession}>
        <AppProvider>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
            <Route path="/register" element={<RegisterPage />} />
            <Route
              path="/"
              element={
                <ProtectedRoute>
                  <Layout>
                    <div>Protected Overview Content</div>
                  </Layout>
                </ProtectedRoute>
              }
            />
            <Route
              path="/history"
              element={
                <ProtectedRoute>
                  <Layout>
                    <div>Protected History Content</div>
                  </Layout>
                </ProtectedRoute>
              }
            />
            <Route
              path="/admin/users"
              element={
                <ProtectedRoute requireAdmin>
                  <Layout>
                    <AdminUsersPage />
                  </Layout>
                </ProtectedRoute>
              }
            />
          </Routes>
        </AppProvider>
      </AuthProvider>
    </MemoryRouter>,
  );
}

describe('Milestone M4 Frontend Auth, Protected Routes, Admin RBAC, and AuthorizedImage', () => {
  const originalFetch = globalThis.fetch;
  const originalCreateObjectURL = URL.createObjectURL;
  const originalRevokeObjectURL = URL.revokeObjectURL;

  beforeEach(() => {
    vi.resetAllMocks();
    window.sessionStorage.clear();
    api.clearAuthToken();

    vi.mocked(api.fetchHealth).mockResolvedValue({
      status: 'ok',
      db: { status: 'ok', latencyMs: 1.0 },
      model: {
        status: 'ready',
        modelId: 'NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1',
        revision: '678da240bd46d5a00d5d0f26cd5e4e129685ca71',
        device: 'cpu',
      },
      noaaCache: { regionsCached: 1 },
      version: '0.3.0',
    });
    vi.mocked(api.fetchCapabilities).mockResolvedValue({
      version: '0.3.0',
      capabilities: {},
    });
    vi.mocked(api.fetchRegions).mockResolvedValue({
      regions: [
        {
          id: 'lakshadweep',
          name: 'Lakshadweep, India',
          marker: { lat: 10.325, lon: 72.875 },
          sourceUrl: 'https://www.coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt',
          latestObservationDate: '2026-12-03',
          fetchedAt: '2026-12-06T12:00:00Z',
          status: 'cached',
        },
      ],
    });
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    URL.createObjectURL = originalCreateObjectURL;
    URL.revokeObjectURL = originalRevokeObjectURL;
    window.sessionStorage.clear();
    api.clearAuthToken();
  });

  it('redirects unauthenticated users from protected routes to /login and skips protected fetches', async () => {
    renderAuthApp(['/history'], null);

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Sign in to ReefGuard AI/i })).toBeInTheDocument();
    });
    expect(screen.queryByText('Protected History Content')).not.toBeInTheDocument();
    expect(api.fetchRegions).not.toHaveBeenCalled();
    expect(api.fetchCapabilities).not.toHaveBeenCalled();
  });

  it('authenticates via LoginPage, persists session, shows user badge, and redirects to requested route', async () => {
    vi.mocked(authApi.loginUser).mockResolvedValue({
      accessToken: 'live-jwt-token-123',
      tokenType: 'bearer',
      expiresAt: '2099-01-01T00:00:00Z',
      user: TEST_RESEARCHER_SESSION.user,
    });

    const user = userEvent.setup();
    renderAuthApp(['/history'], null);

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Sign in to ReefGuard AI/i })).toBeInTheDocument();
    });

    await user.type(screen.getByLabelText(/Email address/i), 'researcher@reefguard.test');
    await user.type(screen.getByLabelText(/Password/i), 'StrongPass123!');
    await user.click(screen.getByRole('button', { name: /Sign in/i }));

    await waitFor(() => {
      expect(authApi.loginUser).toHaveBeenCalledWith({
        email: 'researcher@reefguard.test',
        password: 'StrongPass123!',
      });
      expect(screen.getByText('Protected History Content')).toBeInTheDocument();
    });

    expect(screen.getByText('Test Researcher')).toBeInTheDocument();
    expect(screen.getByText('researcher')).toBeInTheDocument();
    expect(api.fetchRegions).toHaveBeenCalled();
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toContain('live-jwt-token-123');
  });

  it('supports researcher-only registration flow without role selector and validates password confirmation', async () => {
    vi.mocked(authApi.registerUser).mockResolvedValue({
      accessToken: 'reg-jwt-token-456',
      tokenType: 'bearer',
      expiresAt: '2099-01-01T00:00:00Z',
      user: TEST_RESEARCHER_SESSION.user,
    });

    const user = userEvent.setup();
    renderAuthApp(['/register'], null);

    expect(screen.getByRole('heading', { name: /Create a Researcher Account/i })).toBeInTheDocument();
    expect(screen.queryByLabelText(/Role/i)).not.toBeInTheDocument();
    expect(screen.getByText(/creates a/i)).toHaveTextContent('researcher');

    await user.type(screen.getByLabelText(/Full name/i), 'Test Researcher');
    await user.type(screen.getByLabelText(/Email address/i), 'researcher@reefguard.test');
    await user.type(screen.getByLabelText(/Password \(minimum 8 characters\)/i), 'StrongPass123!');
    await user.type(screen.getByLabelText(/Confirm password/i), 'MismatchPass!');
    await user.click(screen.getByRole('button', { name: /Create researcher account/i }));

    expect(screen.getByText(/Passwords do not match/i)).toBeInTheDocument();
    expect(authApi.registerUser).not.toHaveBeenCalled();

    await user.clear(screen.getByLabelText(/Confirm password/i));
    await user.type(screen.getByLabelText(/Confirm password/i), 'StrongPass123!');
    await user.click(screen.getByRole('button', { name: /Create researcher account/i }));

    await waitFor(() => {
      expect(authApi.registerUser).toHaveBeenCalledWith({
        fullName: 'Test Researcher',
        email: 'researcher@reefguard.test',
        password: 'StrongPass123!',
      });
      expect(screen.getByText('Protected Overview Content')).toBeInTheDocument();
    });
  });

  it('AuthorizedImage fetches protected artifacts with Bearer token and revokes object URLs on change/unmount', async () => {
    const createMock = vi
      .fn()
      .mockReturnValueOnce('blob:mock-1')
      .mockReturnValueOnce('blob:mock-2');
    const revokeMock = vi.fn();
    URL.createObjectURL = createMock;
    URL.revokeObjectURL = revokeMock;

    const mockFetch = vi.fn().mockImplementation(() =>
      Promise.resolve(new Response(new Blob(['png-bytes'], { type: 'image/png' }), { status: 200 })),
    );
    globalThis.fetch = mockFetch as unknown as typeof fetch;

    const { rerender, unmount } = render(
      <AuthProvider initialSession={TEST_RESEARCHER_SESSION}>
        <AuthorizedImage
          src="/api/v1/artifacts/11111111-1111-4111-8111-111111111111"
          alt="Protected crop"
        />
      </AuthProvider>,
    );

    await waitFor(() => {
      const img = screen.getByAltText('Protected crop') as HTMLImageElement;
      expect(img.tagName).toBe('IMG');
      expect(img.src).toBe('blob:mock-1');
    });

    const firstCallHeaders = mockFetch.mock.calls[0][1]?.headers as Headers;
    expect(firstCallHeaders.get('Authorization')).toBe(
      `Bearer ${TEST_RESEARCHER_SESSION.accessToken}`,
    );

    // Changing src revokes previous blob URL and fetches new artifact
    rerender(
      <AuthProvider initialSession={TEST_RESEARCHER_SESSION}>
        <AuthorizedImage
          src="/api/v1/artifacts/22222222-2222-4222-8222-222222222222"
          alt="Protected crop"
        />
      </AuthProvider>,
    );

    await waitFor(() => {
      const img = screen.getByAltText('Protected crop') as HTMLImageElement;
      expect(img.src).toBe('blob:mock-2');
    });
    expect(revokeMock).toHaveBeenCalledWith('blob:mock-1');

    // Unmounting revokes current blob URL
    unmount();
    expect(revokeMock).toHaveBeenCalledWith('blob:mock-2');

    // Public static sample asset passes directly without fetch
    mockFetch.mockClear();
    render(
      <AuthProvider initialSession={TEST_RESEARCHER_SESSION}>
        <AuthorizedImage src="/samples/noaa-healthy-coral.png" alt="Public sample" />
      </AuthProvider>,
    );
    const sampleImg = screen.getByAltText('Public sample') as HTMLImageElement;
    expect(sampleImg.src).toContain('/samples/noaa-healthy-coral.png');
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it('blocks researcher role from /admin/users with 403 Access Denied and hides Admin Users nav link', async () => {
    renderAuthApp(['/admin/users'], TEST_RESEARCHER_SESSION);

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /403 Access Denied/i })).toBeInTheDocument();
    });
    expect(screen.queryByRole('link', { name: /Admin Users/i })).not.toBeInTheDocument();
    expect(authApi.fetchAdminUsers).not.toHaveBeenCalled();
  });

  it('allows administrator to view Admin Users, disables self-demotion, and promotes researcher', async () => {
    const researcherUser: UserSummary = {
      id: '00000000-0000-4000-8000-000000000099',
      email: 'alice@reefguard.test',
      fullName: 'Alice Researcher',
      role: 'researcher',
      isActive: true,
      createdAt: '2026-12-02T00:00:00Z',
    };
    const adminUser = TEST_ADMIN_SESSION.user;

    vi.mocked(authApi.fetchAdminUsers).mockResolvedValue({
      items: [adminUser, researcherUser],
      total: 2,
    });
    vi.mocked(authApi.updateAdminUserRole).mockResolvedValue({
      ...researcherUser,
      role: 'administrator',
    });

    const user = userEvent.setup();
    renderAuthApp(['/admin/users'], TEST_ADMIN_SESSION);

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /User & Role Management/i })).toBeInTheDocument();
      expect(screen.getByText('Alice Researcher')).toBeInTheDocument();
    });

    expect(screen.getAllByRole('link', { name: /Admin Users/i }).length).toBeGreaterThanOrEqual(1);
    const demoteSelfBtn = screen.getByRole('button', { name: /Demote to researcher/i });
    expect(demoteSelfBtn).toBeDisabled();

    const promoteBtn = screen.getByRole('button', { name: /Promote to administrator/i });
    await user.click(promoteBtn);

    await waitFor(() => {
      expect(authApi.updateAdminUserRole).toHaveBeenCalledWith(
        researcherUser.id,
        'administrator',
      );
      expect(screen.getAllByRole('button', { name: /Demote to researcher/i })).toHaveLength(2);
    });
  });

  it('logs out cleanly, calls /auth/logout, clears storage, and redirects to /login', async () => {
    vi.mocked(authApi.logoutUser).mockResolvedValue({ ok: true });
    const user = userEvent.setup();

    renderAuthApp(['/'], TEST_RESEARCHER_SESSION);

    await waitFor(() => {
      expect(screen.getByText('Protected Overview Content')).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /Logout/i }));

    await waitFor(() => {
      expect(authApi.logoutUser).toHaveBeenCalledTimes(1);
      expect(screen.getByRole('heading', { name: /Sign in to ReefGuard AI/i })).toBeInTheDocument();
    });
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBeNull();
  });
});
