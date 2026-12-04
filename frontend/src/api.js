// Thin wrappers around the FastAPI backend contract.

export async function getHealth() {
  const res = await fetch('/health');
  if (!res.ok) throw new Error(`health ${res.status}`);
  return res.json();
}

export async function getStatus() {
  const res = await fetch('/status');
  if (!res.ok) throw new Error(`status ${res.status}`);
  return res.json();
}

export async function getMetrics() {
  const res = await fetch('/metrics');
  if (!res.ok) throw new Error(`metrics ${res.status}`);
  return res.json();
}

export async function predict(file) {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch('/predict', { method: 'POST', body: formData });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail =
      typeof data.detail === 'string'
        ? data.detail
        : data.detail?.detail || data.message || `request failed (${res.status})`;
    const err = new Error(detail);
    err.status = res.status;
    err.errorCode = data.error_code || data.detail?.error_code || null;
    err.missingArtifacts = data.missing_artifacts || null;
    throw err;
  }
  return data;
}
