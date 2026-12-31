import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from 'react';
import { fetchCurrentUser, loginUser, registerUser } from '../api/authApi';
import {
  clearAccessToken,
  getAccessToken,
  setAccessToken,
} from '../utils/authStorage';

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [isInitializing, setIsInitializing] = useState(true);
  const [sessionNotice, setSessionNotice] = useState('');

  useEffect(() => {
    let active = true;

    async function bootstrapSession() {
      const token = getAccessToken();
      if (!token) {
        if (active) setIsInitializing(false);
        return;
      }

      try {
        const profile = await fetchCurrentUser();
        if (active) {
          setUser(profile);
        }
      } catch {
        clearAccessToken();
        if (active) {
          setUser(null);
        }
      } finally {
        if (active) setIsInitializing(false);
      }
    }

    bootstrapSession();

    const handleUnauthorized = (event) => {
      clearAccessToken();
      setUser(null);
      setSessionNotice(
        event?.detail?.message ||
          'Your session has expired or is invalid. Please sign in again.',
      );
    };

    window.addEventListener('auth:unauthorized', handleUnauthorized);
    return () => {
      active = false;
      window.removeEventListener('auth:unauthorized', handleUnauthorized);
    };
  }, []);

  const login = useCallback(async ({ email, password }) => {
    const data = await loginUser({ email, password });
    setAccessToken(data.access_token);
    setUser(data.user);
    setSessionNotice('');
    return data;
  }, []);

  const register = useCallback(async ({ name, email, password }) => {
    const data = await registerUser({ name, email, password });
    setAccessToken(data.access_token);
    setUser(data.user);
    setSessionNotice('');
    return data;
  }, []);

  const logout = useCallback(() => {
    clearAccessToken();
    setUser(null);
    setSessionNotice('');
  }, []);

  const clearSessionNotice = useCallback(() => {
    setSessionNotice('');
  }, []);

  const value = useMemo(
    () => ({
      user,
      isAuthenticated: Boolean(user),
      isInitializing,
      sessionNotice,
      clearSessionNotice,
      login,
      register,
      logout,
    }),
    [
      user,
      isInitializing,
      sessionNotice,
      clearSessionNotice,
      login,
      register,
      logout,
    ],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return ctx;
}
