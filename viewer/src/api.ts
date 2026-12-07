import type {
  EvolutionDetail,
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
    throw new Error(`${res.status} ${text}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  listRuns: () => getJson<{ runs: RunSummary[] }>('/api/runs').then((d) => d.runs),
  getOverview: (runId: string) =>
    getJson<RunOverview>(`/api/runs/${encodeURIComponent(runId)}/overview`),
  getTask: (runId: string, taskId: string) =>
    getJson<TaskDetail>(
      `/api/runs/${encodeURIComponent(runId)}/tasks/${encodeURIComponent(taskId)}`
    ),
  getTaskFile: (runId: string, taskId: string, filePath: string) =>
    getJson<TaskFilePayload>(
      `/api/runs/${encodeURIComponent(runId)}/tasks/${encodeURIComponent(taskId)}/file?path=${encodeURIComponent(filePath)}`
    ),
  getTrace: (runId: string, traceId: string) =>
    getJson<TraceDetail>(
      `/api/runs/${encodeURIComponent(runId)}/traces/${encodeURIComponent(traceId)}`
    ),
  getEvolution: (runId: string, taskId: string) =>
    getJson<EvolutionDetail>(
      `/api/runs/${encodeURIComponent(runId)}/evolution/${encodeURIComponent(taskId)}`
    ),
};
