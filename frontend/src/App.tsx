import { BrowserRouter, Link, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { ProtectedRoute } from './components/ProtectedRoute';
import { AppProvider } from './context/AppContext';
import { AuthProvider } from './context/AuthContext';
import { AboutPage } from './pages/AboutPage';
import { AdminUsersPage } from './pages/AdminUsersPage';
import { ClimatePage } from './pages/ClimatePage';
import { HistoryPage } from './pages/HistoryPage';
import { LoginPage } from './pages/LoginPage';
import { MapPage } from './pages/MapPage';
import { NewSurveyPage } from './pages/NewSurveyPage';
import { OverviewPage } from './pages/OverviewPage';
import { RegisterPage } from './pages/RegisterPage';
import { ResearchPage } from './pages/ResearchPage';
import { SurveyDetailPage } from './pages/SurveyDetailPage';

function NotFoundPage() {
  return (
    <div className="rounded-xl border border-[#DCE5EB] bg-white p-8 text-center">
      <h1 className="text-xl font-semibold text-[#172D3B]">Page not found</h1>
      <p className="mt-2 text-sm text-[#526879]">
        The requested route does not exist in this Semester I ReefGuard AI console.
      </p>
      <Link
        to="/"
        className="mt-4 inline-block rounded-md bg-[#087F83] px-4 py-2 text-sm font-medium text-white hover:bg-[#05686D]"
      >
        Return to Overview
      </Link>
    </div>
  );
}

export function AppRoutes() {
  return (
    <AuthProvider>
      <AppProvider>
        <Routes>
          <Route path="/login" element={<LoginPage />} />
          <Route path="/register" element={<RegisterPage />} />
          <Route
            path="/"
            element={
              <ProtectedRoute>
                <Layout>
                  <OverviewPage />
                </Layout>
              </ProtectedRoute>
            }
          />
          <Route
            path="/analysis/new"
            element={
              <ProtectedRoute>
                <Layout>
                  <NewSurveyPage />
                </Layout>
              </ProtectedRoute>
            }
          />
          <Route
            path="/map"
            element={
              <ProtectedRoute>
                <Layout>
                  <MapPage />
                </Layout>
              </ProtectedRoute>
            }
          />
          <Route
            path="/climate"
            element={
              <ProtectedRoute>
                <Layout>
                  <ClimatePage />
                </Layout>
              </ProtectedRoute>
            }
          />
          <Route
            path="/history"
            element={
              <ProtectedRoute>
                <Layout>
                  <HistoryPage />
                </Layout>
              </ProtectedRoute>
            }
          />
          <Route
            path="/history/:id"
            element={
              <ProtectedRoute>
                <Layout>
                  <SurveyDetailPage />
                </Layout>
              </ProtectedRoute>
            }
          />
          <Route
            path="/research"
            element={
              <ProtectedRoute>
                <Layout>
                  <ResearchPage />
                </Layout>
              </ProtectedRoute>
            }
          />
          <Route
            path="/about"
            element={
              <ProtectedRoute>
                <Layout>
                  <AboutPage />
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
          <Route
            path="*"
            element={
              <ProtectedRoute>
                <Layout>
                  <NotFoundPage />
                </Layout>
              </ProtectedRoute>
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
