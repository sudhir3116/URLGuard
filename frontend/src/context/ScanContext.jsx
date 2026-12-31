import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from 'react';
import { extractApiError } from '../api/client';
import {
  createScan,
  deleteScanById,
  getScanById,
  listScans,
} from '../api/scansApi';
import { useAuth } from './AuthContext';

const ScanContext = createContext(null);

export const PAGE_LIMIT = 50;

export function ScanProvider({ children }) {
  const { isAuthenticated } = useAuth();

  const [scans, setScans] = useState([]);
  const [totalScans, setTotalScans] = useState(0);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState('');

  const [activeScan, setActiveScan] = useState(null);
  const [scanning, setScanning] = useState(false);
  const [scanError, setScanError] = useState('');
  const [deletingId, setDeletingId] = useState(null);

  const refreshHistory = useCallback(async (skip = 0, limit = PAGE_LIMIT) => {
    setHistoryLoading(true);
    setHistoryError('');
    try {
      const data = await listScans({ skip, limit });
      const items = data.items || [];
      setScans(items);
      setTotalScans(data.total || 0);
      setActiveScan((prev) => prev || items[0] || null);
      return data;
    } catch (err) {
      setHistoryError(extractApiError(err, 'Failed to load scan history.'));
      return null;
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    if (isAuthenticated) {
      refreshHistory(0, PAGE_LIMIT);
    } else {
      setScans([]);
      setTotalScans(0);
      setActiveScan(null);
    }
  }, [isAuthenticated, refreshHistory]);

  const submitUrlScan = useCallback(
    async ({ url, include_explanation = true, top_k = 5, confidence_threshold }) => {
      setScanError('');
      setScanning(true);
      try {
        const payload = { url, include_explanation, top_k };
        if (confidence_threshold !== undefined && confidence_threshold !== null) {
          payload.confidence_threshold = confidence_threshold;
        }
        const result = await createScan(payload);
        setActiveScan(result);
        await refreshHistory(0, PAGE_LIMIT);
        return result;
      } catch (err) {
        const msg = extractApiError(err, 'Failed to analyze URL.');
        setScanError(msg);
        throw err;
      } finally {
        setScanning(false);
      }
    },
    [refreshHistory],
  );

  const selectScan = useCallback(async (scanId) => {
    setHistoryError('');
    try {
      const detail = await getScanById(scanId);
      setActiveScan(detail);
      return detail;
    } catch (err) {
      setHistoryError(extractApiError(err, 'Failed to load scan details.'));
      return null;
    }
  }, []);

  const removeScan = useCallback(
    async (scanId) => {
      setHistoryError('');
      setDeletingId(scanId);
      try {
        await deleteScanById(scanId);
        setActiveScan((prev) =>
          String(prev?.id) === String(scanId) ? null : prev,
        );
        await refreshHistory(0, PAGE_LIMIT);
      } catch (err) {
        setHistoryError(extractApiError(err, 'Failed to delete scan record.'));
      } finally {
        setDeletingId(null);
      }
    },
    [refreshHistory],
  );

  const value = useMemo(
    () => ({
      scans,
      totalScans,
      historyLoading,
      historyError,
      activeScan,
      setActiveScan,
      scanning,
      scanError,
      setScanError,
      deletingId,
      refreshHistory,
      submitUrlScan,
      selectScan,
      removeScan,
    }),
    [
      scans,
      totalScans,
      historyLoading,
      historyError,
      activeScan,
      scanning,
      scanError,
      deletingId,
      refreshHistory,
      submitUrlScan,
      selectScan,
      removeScan,
    ],
  );

  return <ScanContext.Provider value={value}>{children}</ScanContext.Provider>;
}

export function useScans() {
  const ctx = useContext(ScanContext);
  if (!ctx) {
    throw new Error('useScans must be used within a ScanProvider');
  }
  return ctx;
}
