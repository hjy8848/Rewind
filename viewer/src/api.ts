import type {
  EvolutionDetail,
  RunMetrics,
  RunOverview,
  RunSummary,
  TaskDetail,
  TaskFilePayload,
  TraceDetail,
} from './types';

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) {
    const text = await res.text();
    let detail = text;
    try {
      detail = (JSON.parse(text) as { detail?: string }).detail ?? text;
    } catch {
      /* keep raw text */
    }
    throw new Error(`${url} → ${res.status} ${detail}`);
  }
  return res.json() as Promise<T>;
}

const enc = encodeURIComponent;

export const api = {
  listRuns: () => getJson<{ runs: RunSummary[] }>('/api/runs').then((d) => d.runs),
  getOverview: (runId: string) => getJson<RunOverview>(`/api/runs/${enc(runId)}/overview`),
  getMetrics: (runId: string) => getJson<RunMetrics>(`/api/runs/${enc(runId)}/metrics`),
  getTask: (runId: string, taskId: string) =>
    getJson<TaskDetail>(`/api/runs/${enc(runId)}/tasks/${enc(taskId)}`),
  getTaskFile: (runId: string, taskId: string, filePath: string) =>
    getJson<TaskFilePayload>(
      `/api/runs/${enc(runId)}/tasks/${enc(taskId)}/file?path=${enc(filePath)}`
    ),
  getTrace: (runId: string, traceId: string) =>
    getJson<TraceDetail>(`/api/runs/${enc(runId)}/traces/${enc(traceId)}`),
  getEvolution: (runId: string, taskId: string) =>
    getJson<EvolutionDetail>(`/api/runs/${enc(runId)}/evolution/${enc(taskId)}`),
};
