/** Klien HTTP tipis untuk berkomunikasi dengan backend FastAPI DeliverIQ. */

import type {
  BatchPredictionResponse,
  DiagnosticsResponse,
  MetadataResponse,
  SimulatorResponse,
  SingleOrderPayload,
  SinglePredictionResponse,
} from './types';

// Gunakan VITE_API_BASE_URL jika frontend di-deploy terpisah (mis. Vercel -> Render); default kosong (same-origin/proxy)
const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    let message = `Request gagal (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) {
        message = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // Abaikan jika respons error bukan JSON
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export function fetchMetadata(): Promise<MetadataResponse> {
  return requestJson<MetadataResponse>('/api/metadata');
}

export function predictSingleOrder(payload: SingleOrderPayload): Promise<SinglePredictionResponse> {
  return requestJson<SinglePredictionResponse>('/api/predict/single', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function predictBatchCsv(file: File, threshold: number): Promise<BatchPredictionResponse> {
  const form = new FormData();
  form.append('file', file);
  form.append('threshold', String(threshold));
  return requestJson<BatchPredictionResponse>('/api/predict/batch', {
    method: 'POST',
    body: form,
  });
}

export function predictSampleBatch(threshold: number): Promise<BatchPredictionResponse> {
  return requestJson<BatchPredictionResponse>(`/api/predict/sample-batch?threshold=${encodeURIComponent(threshold)}`);
}

export function fetchSimulatorData(): Promise<SimulatorResponse> {
  return requestJson<SimulatorResponse>('/api/simulator');
}

export function fetchDiagnostics(): Promise<DiagnosticsResponse> {
  return requestJson<DiagnosticsResponse>('/api/diagnostics');
}
