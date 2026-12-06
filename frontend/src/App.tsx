import { BrowserRouter, Link, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { AppProvider } from './context/AppContext';
import { AboutPage } from './pages/AboutPage';
import { ClimatePage } from './pages/ClimatePage';
import { HistoryPage } from './pages/HistoryPage';
import { MapPage } from './pages/MapPage';
import { NewSurveyPage } from './pages/NewSurveyPage';
import { OverviewPage } from './pages/OverviewPage';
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
    <AppProvider>
      <Layout>
        <Routes>
          <Route path="/" element={<OverviewPage />} />
          <Route path="/analysis/new" element={<NewSurveyPage />} />
          <Route path="/map" element={<MapPage />} />
          <Route path="/climate" element={<ClimatePage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/history/:id" element={<SurveyDetailPage />} />
          <Route path="/research" element={<ResearchPage />} />
          <Route path="/about" element={<AboutPage />} />
          <Route path="*" element={<NotFoundPage />} />
        </Routes>
      </Layout>
    </AppProvider>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AppRoutes />
    </BrowserRouter>
  );
}
