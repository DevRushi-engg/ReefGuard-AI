import React, { Suspense, lazy } from 'react';
import { BrowserRouter, Link, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { ProtectedRoute } from './components/ProtectedRoute';
import { AppProvider } from './context/AppContext';
import { AuthProvider } from './context/AuthContext';

const LoginPage = lazy(() =>
  import('./pages/LoginPage').then((m) => ({ default: m.LoginPage })),
);
const RegisterPage = lazy(() =>
  import('./pages/RegisterPage').then((m) => ({ default: m.RegisterPage })),
);
const OverviewPage = lazy(() =>
  import('./pages/OverviewPage').then((m) => ({ default: m.OverviewPage })),
);
const NewSurveyPage = lazy(() =>
  import('./pages/NewSurveyPage').then((m) => ({ default: m.NewSurveyPage })),
);
const MapPage = lazy(() => import('./pages/MapPage').then((m) => ({ default: m.MapPage })));
const ClimatePage = lazy(() =>
  import('./pages/ClimatePage').then((m) => ({ default: m.ClimatePage })),
);
const HistoryPage = lazy(() =>
  import('./pages/HistoryPage').then((m) => ({ default: m.HistoryPage })),
);
const SurveyDetailPage = lazy(() =>
  import('./pages/SurveyDetailPage').then((m) => ({ default: m.SurveyDetailPage })),
);
const ResearchPage = lazy(() =>
  import('./pages/ResearchPage').then((m) => ({ default: m.ResearchPage })),
);
const AboutPage = lazy(() =>
  import('./pages/AboutPage').then((m) => ({ default: m.AboutPage })),
);
const AdminUsersPage = lazy(() =>
  import('./pages/AdminUsersPage').then((m) => ({ default: m.AdminUsersPage })),
);

function RouteLoadingFallback({ fullScreen = false }: { fullScreen?: boolean }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className={
        fullScreen
          ? 'flex min-h-screen items-center justify-center bg-[var(--rg-bg)] p-8 text-sm text-[var(--rg-secondary)]'
          : 'flex min-h-[240px] items-center justify-center rounded-xl border border-[var(--rg-border)] bg-[var(--rg-panel)] p-8 text-sm text-[var(--rg-secondary)]'
      }
    >
      Loading view…
    </div>
  );
}

function NotFoundPage() {
  return (
    <div className="rounded-xl border border-[var(--rg-border)] bg-[var(--rg-panel)] p-8 text-center">
      <h1 className="text-xl font-semibold text-[var(--rg-text)]">Page not found</h1>
      <p className="mx-auto mt-2 max-w-[72ch] text-sm text-[var(--rg-secondary)]">
        The requested route does not exist in this ReefGuard AI console.
      </p>
      <Link
        to="/"
        className="mt-4 inline-flex min-h-[44px] items-center rounded-md bg-[var(--rg-primary-ink)] px-4 py-2 text-sm font-medium text-white hover:bg-[var(--rg-primary-hover)]"
      >
        Return to Overview
      </Link>
    </div>
  );
}

function ProtectedShell({
  children,
  requireAdmin = false,
}: {
  children: React.ReactNode;
  requireAdmin?: boolean;
}) {
  return (
    <ProtectedRoute requireAdmin={requireAdmin}>
      <Layout>
        <Suspense fallback={<RouteLoadingFallback />}>{children}</Suspense>
      </Layout>
    </ProtectedRoute>
  );
}

export function AppRoutes() {
  return (
    <AuthProvider>
      <AppProvider>
        <Routes>
          <Route
            path="/login"
            element={
              <Suspense fallback={<RouteLoadingFallback fullScreen />}>
                <LoginPage />
              </Suspense>
            }
          />
          <Route
            path="/register"
            element={
              <Suspense fallback={<RouteLoadingFallback fullScreen />}>
                <RegisterPage />
              </Suspense>
            }
          />
          <Route
            path="/"
            element={
              <ProtectedShell>
                <OverviewPage />
              </ProtectedShell>
            }
          />
          <Route
            path="/analysis/new"
            element={
              <ProtectedShell>
                <NewSurveyPage />
              </ProtectedShell>
            }
          />
          <Route
            path="/map"
            element={
              <ProtectedShell>
                <MapPage />
              </ProtectedShell>
            }
          />
          <Route
            path="/climate"
            element={
              <ProtectedShell>
                <ClimatePage />
              </ProtectedShell>
            }
          />
          <Route
            path="/history"
            element={
              <ProtectedShell>
                <HistoryPage />
              </ProtectedShell>
            }
          />
          <Route
            path="/history/:id"
            element={
              <ProtectedShell>
                <SurveyDetailPage />
              </ProtectedShell>
            }
          />
          <Route
            path="/research"
            element={
              <ProtectedShell>
                <ResearchPage />
              </ProtectedShell>
            }
          />
          <Route
            path="/about"
            element={
              <ProtectedShell>
                <AboutPage />
              </ProtectedShell>
            }
          />
          <Route
            path="/admin/users"
            element={
              <ProtectedShell requireAdmin>
                <AdminUsersPage />
              </ProtectedShell>
            }
          />
          <Route
            path="*"
            element={
              <ProtectedShell>
                <NotFoundPage />
              </ProtectedShell>
            }
          />
        </Routes>
      </AppProvider>
    </AuthProvider>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AppRoutes />
    </BrowserRouter>
  );
}
