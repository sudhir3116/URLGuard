import { Navigate, Route, Routes, useLocation } from 'react-router-dom';
import { AnimatePresence } from 'framer-motion';
import AppShell from './components/AppShell';
import ProtectedRoute from './components/ProtectedRoute';
import DashboardPage from './pages/DashboardPage';
import LoginPage from './pages/LoginPage';
import RegisterPage from './pages/RegisterPage';
import ReliabilityPage from './pages/ReliabilityPage';
import ScanHistoryPage from './pages/ScanHistoryPage';
import ThreatAnalyticsPage from './pages/ThreatAnalyticsPage';
import UrlAnalysisPage from './pages/UrlAnalysisPage';

export default function App() {
  const location = useLocation();

  return (
    <AnimatePresence mode="wait">
      <Routes location={location} key={location.pathname}>
        <Route path="/login" element={<LoginPage />} />
        <Route path="/register" element={<RegisterPage />} />

        <Route element={<ProtectedRoute />}>
          <Route element={<AppShell />}>
            <Route path="/dashboard" element={<DashboardPage />} />
            <Route path="/analysis" element={<UrlAnalysisPage />} />
            <Route path="/analytics" element={<ThreatAnalyticsPage />} />
            <Route path="/history" element={<ScanHistoryPage />} />
            <Route path="/reliability" element={<ReliabilityPage />} />
          </Route>
        </Route>

        <Route path="*" element={<Navigate to="/dashboard" replace />} />
      </Routes>
    </AnimatePresence>
  );
}
