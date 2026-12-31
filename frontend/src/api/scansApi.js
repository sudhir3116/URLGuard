import apiClient from './client';

export async function createScan({ url, include_explanation = true, top_k = 5 }) {
  const { data } = await apiClient.post('/api/scans', {
    url,
    include_explanation,
    top_k,
  });
  return data;
}

export async function listScans({ skip = 0, limit = 20 } = {}) {
  const { data } = await apiClient.get('/api/scans', {
    params: { skip, limit },
  });
  return data;
}

export async function getScanById(scanId) {
  const { data } = await apiClient.get(`/api/scans/${scanId}`);
  return data;
}

export async function deleteScanById(scanId) {
  await apiClient.delete(`/api/scans/${scanId}`);
}
