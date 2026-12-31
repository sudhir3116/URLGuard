import axios from 'axios';
import { clearAccessToken, getAccessToken } from '../utils/authStorage';

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.trim() || 'http://127.0.0.1:8000';

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
});

apiClient.interceptors.request.use(
  (config) => {
    const token = getAccessToken();
    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  },
  (error) => Promise.reject(error),
);

apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    const status = error?.response?.status;
    const requestUrl = error?.config?.url || '';
    const isAuthAttempt =
      requestUrl.includes('/api/auth/login') ||
      requestUrl.includes('/api/auth/register');

    if (status === 401 && !isAuthAttempt) {
      clearAccessToken();
      window.dispatchEvent(
        new CustomEvent('auth:unauthorized', {
          detail: {
            message:
              error?.response?.data?.detail ||
              'Your session has expired or is invalid. Please sign in again.',
          },
        }),
      );
    }

    return Promise.reject(error);
  },
);

/**
 * Normalize FastAPI HTTPException & Pydantic 422 validation errors into a readable message.
 */
export function extractApiError(error, fallback = 'An unexpected error occurred.') {
  if (!error) return fallback;

  if (error.code === 'ECONNABORTED') {
    return 'Request timed out. Please try again.';
  }

  if (!error.response) {
    return 'Unable to reach the API server. Please ensure the backend is running.';
  }

  const { data, status } = error.response;
  const detail = data?.detail;

  if (typeof detail === 'string' && detail.trim()) {
    return detail;
  }

  if (Array.isArray(detail) && detail.length > 0) {
    return detail
      .map((item) => {
        const field = Array.isArray(item.loc)
          ? item.loc.filter((part) => part !== 'body').join('.')
          : '';
        return field ? `${field}: ${item.msg}` : item.msg;
      })
      .join(' | ');
  }

  if (status === 429) {
    return 'Too many requests. Please wait a moment and try again.';
  }

  return fallback;
}

export default apiClient;
