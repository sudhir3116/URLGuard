const TOKEN_KEY = 'urlguard_access_token';

export function getAccessToken() {
  try {
    return window.localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setAccessToken(token) {
  try {
    if (token) {
      window.localStorage.setItem(TOKEN_KEY, token);
    }
  } catch {
    // Ignore storage quota / privacy mode errors gracefully
  }
}

export function clearAccessToken() {
  try {
    window.localStorage.removeItem(TOKEN_KEY);
  } catch {
    // Ignore storage errors
  }
}
