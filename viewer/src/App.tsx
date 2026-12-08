import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BarChart3,
  FileText,
  GitCompareArrows,
  Keyboard,
  PlaySquare,
  RefreshCw,
  Search,
  X,
} from 'lucide-react';
import { api } from './api';
import { EvolutionDiffView } from './components/EvolutionDiffView';
import { ExperimentChartsView } from './components/ExperimentChartsView';
import { TaskExplorerView } from './components/TaskExplorerView';
import { TraceReplayView } from './components/TraceReplayView';
import type { RunOverview, RunSummary, TabId, TaskDetail } from './types';

const TABS: { id: TabId; num: string; label: string; icon: typeof FileText; keyHint: string }[] = [
  { id: 'task', num: '01', label: '题目浏览', icon: FileText, keyHint: '1' },
  { id: 'trace', num: '02', label: '轨迹回放', icon: PlaySquare, keyHint: '2' },
  { id: 'evolution', num: '03', label: '演化对比', icon: GitCompareArrows, keyHint: '3' },
  { id: 'charts', num: '04', label: '实验可视化', icon: BarChart3, keyHint: '4' },
];

export function App() {
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [runId, setRunId] = useState<string>('');
  const [overview, setOverview] = useState<RunOverview | null>(null);
  const [taskId, setTaskId] = useState<string>('');
  const [taskDetail, setTaskDetail] = useState<TaskDetail | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>('task');
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(null);
  const [search, setSearch] = useState('');
  const [filterMode, setFilterMode] = useState<'all' | 'rewound' | 'evolved'>('all');
  const [liveConnected, setLiveConnected] = useState(false);
  const [showShortcuts, setShowShortcuts] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const searchRef = useRef<HTMLInputElement | null>(null);
  const taskIdRef = useRef<string>('');
  taskIdRef.current = taskId;

  const loadRuns = useCallback(async () => {
    try {
      const list = await api.listRuns();
      setRuns(list);
      setRunId((prev) => (prev && list.some((r) => r.run_id === prev) ? prev : list[0]?.run_id ?? ''));
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load runs');
    }
  }, []);

  const loadOverview = useCallback(async (id: string) => {
    if (!id) return;
    try {
      const data = await api.getOverview(id);
      setOverview(data);
      setError(null);
      setTaskId((prev) => {
        if (prev && data.tasks.some((t) => t.task_id === prev)) return prev;
        const preferred =
          data.tasks.find((t) => t.parent_task_id && t.solver_trace_count > 0)?.task_id ??
          data.tasks[0]?.task_id ??
          '';
        return preferred;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load run overview');
    }
  }, []);

  const loadTask = useCallback(async (rId: string, tId: string) => {
    if (!rId || !tId) {
      setTaskDetail(null);
      return;
    }
    try {
      const detail = await api.getTask(rId, tId);
      setTaskDetail(detail);
      setError(null);
      setSelectedTraceId((prev) =>
        prev && detail.traces.some((tr) => tr.trace_id === prev)
          ? prev
          : detail.traces[0]?.trace_id ?? null
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load task');
    }
  }, []);

  useEffect(() => {
    void loadRuns();
  }, [loadRuns]);

  useEffect(() => {
    if (runId) void loadOverview(runId);
  }, [runId, loadOverview]);

  useEffect(() => {
    if (runId && taskId) void loadTask(runId, taskId);
  }, [runId, taskId, loadTask]);

  // Live SSE updates (scoped strictly to runId so switching tasks never aborts the stream)
  useEffect(() => {
    if (!runId) return;
    const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/stream`);
    es.addEventListener('connected', () => setLiveConnected(true));
    es.addEventListener('run_updated', () => {
      void loadOverview(runId);
      if (taskIdRef.current) void loadTask(runId, taskIdRef.current);
    });
    es.onerror = () => setLiveConnected(false);
    return () => {
      es.close();
      setLiveConnected(false);
    };
  }, [runId, loadOverview, loadTask]);

  const filteredTasks = useMemo(() => {
    if (!overview) return [];
    const q = search.trim().toLowerCase();
    return overview.tasks.filter((t) => {
      if (filterMode === 'rewound' && t.k_star === 0 && t.initial_k_star === 0) return false;
      if (filterMode === 'evolved' && !t.parent_task_id) return false;
      if (!q) return true;
      return (
        t.task_id.toLowerCase().includes(q) ||
        t.title.toLowerCase().includes(q) ||
        t.task_category.toLowerCase().includes(q)
      );
    });
  }, [overview, search, filterMode]);

  // Global keyboard shortcuts (1-4 tabs, j/k tasks, / search, ? help)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        e.target instanceof HTMLSelectElement
      ) {
        if (e.key === 'Escape') (e.target as HTMLElement).blur();
        return;
      }
      if (e.key === '/') {
        e.preventDefault();
        searchRef.current?.focus();
      } else if (e.key === '?') {
        e.preventDefault();
        setShowShortcuts((v) => !v);
      } else if (e.key === 'Escape') {
        setShowShortcuts(false);
      } else if (e.key === '1') {
        setActiveTab('task');
      } else if (e.key === '2') {
        setActiveTab('trace');
      } else if (e.key === '3') {
        setActiveTab('evolution');
      } else if (e.key === '4') {
        setActiveTab('charts');
      } else if (e.key === 'j' || e.key === 'k') {
        if (filteredTasks.length === 0) return;
        const idx = filteredTasks.findIndex((t) => t.task_id === taskId);
        const nextIdx =
          e.key === 'j'
            ? Math.min(filteredTasks.length - 1, idx + 1)
            : Math.max(0, idx - 1);
        if (filteredTasks[nextIdx]) setTaskId(filteredTasks[nextIdx].task_id);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [filteredTasks, taskId]);

  const handleOpenTraceFromChart = (traceId: string) => {
    setSelectedTraceId(traceId);
    setActiveTab('trace');
  };

  return (
    <div className="flex h-screen w-screen flex-col bg-[#09090b] text-[#f4f4f5]">
      {/* Top Bar */}
      <header className="flex h-12 shrink-0 items-center justify-between border-b border-white/[0.08] bg-[#0c0d11] px-4">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1.5 font-mono text-[13px] tracking-tight">
            <span className="font-semibold text-zinc-100">rewind</span>
            <span className="text-zinc-600">/</span>
            <span className="text-zinc-400">explorer</span>
          </div>

          <div className="h-4 w-px bg-white/[0.08]" />

          <select
            value={runId}
            onChange={(e) => {
              setRunId(e.target.value);
              setTaskId('');
              setTaskDetail(null);
              setSelectedTraceId(null);
              setError(null);
            }}
            aria-label="Select run"
            className="rounded-md border border-white/[0.08] bg-[#13141a] px-2.5 py-1 font-mono text-[12px] text-zinc-200 focus:border-indigo-500/50 focus:outline-none"
          >
            {runs.length === 0 ? (
              <option value="">No runs found</option>
            ) : (
              runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id} ({r.condition})
                </option>
              ))
            )}
          </select>

          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-medium ${
              liveConnected
                ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                : 'border-white/[0.08] bg-white/[0.03] text-zinc-500'
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                liveConnected ? 'bg-emerald-400 animate-pulse' : 'bg-zinc-600'
              }`}
            />
            Live
          </span>
        </div>

        {/* 4 Core Workspace Tabs */}
        <nav className="flex shrink-0 items-center gap-1 rounded-lg border border-white/[0.07] bg-[#09090b] p-0.5">
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex shrink-0 whitespace-nowrap items-center gap-1.5 rounded-md px-2.5 py-1 text-[12px] font-medium transition-colors ${
                  active
                    ? 'bg-white/[0.1] text-zinc-100'
                    : 'text-zinc-400 hover:bg-white/[0.04] hover:text-zinc-200'
                }`}
              >
                <Icon className={`h-3.5 w-3.5 ${active ? 'text-indigo-400' : 'text-zinc-500'}`} />
                <span className="font-mono text-[10.5px] text-zinc-500">{tab.num}</span>
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Right Status & Shortcuts */}
        <div className="flex items-center gap-2">
          {overview && (
            <div className="hidden xl:flex items-center gap-2 rounded-md border border-white/[0.07] bg-[#111218] px-2.5 py-1 font-mono text-[11px] text-zinc-400 tabular-nums">
              <span>{overview.budget.total_gpu_hours.toFixed(2)}h GPU</span>
              <span className="text-zinc-700">·</span>
              <span>{overview.budget.total_rollouts} rollouts</span>
              <span className="text-zinc-700">·</span>
              <span>${overview.budget.total_api_cost_usd.toFixed(2)}</span>
            </div>
          )}

          <button
            onClick={() => {
              void loadRuns();
              if (runId) void loadOverview(runId);
              if (runId && taskId) void loadTask(runId, taskId);
            }}
            title="Refresh"
            className="rounded-md border border-white/[0.08] bg-white/[0.03] p-1.5 text-zinc-400 hover:bg-white/[0.08] hover:text-zinc-200"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>

          <button
            onClick={() => setShowShortcuts((v) => !v)}
            title="Keyboard shortcuts (?)"
            className="rounded-md border border-white/[0.08] bg-white/[0.03] p-1.5 text-zinc-400 hover:bg-white/[0.08] hover:text-zinc-200"
          >
            <Keyboard className="h-3.5 w-3.5" />
          </button>
        </div>
      </header>

      {error && (
        <div className="border-b border-rose-500/30 bg-rose-500/10 px-4 py-1.5 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Main Split Workspace */}
      <div className="flex flex-1 min-h-0">
        {/* Left Sidebar: Task Selector */}
        <aside className="flex w-72 shrink-0 flex-col border-r border-white/[0.08] bg-[#0b0c10]">
          <div className="border-b border-white/[0.07] p-3 space-y-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-zinc-500" />
              <input
                ref={searchRef}
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter tasks... (/)"
                className="w-full rounded-md border border-white/[0.08] bg-[#111218] py-1.5 pl-8 pr-3 text-[12px] text-zinc-200 placeholder:text-zinc-600 focus:border-indigo-500/50 focus:outline-none"
              />
            </div>

            <div className="flex items-center gap-1">
              {(
                [
                  ['all', 'All'],
                  ['rewound', 'k* > 0'],
                  ['evolved', 'Evolved'],
                ] as const
              ).map(([mode, label]) => (
                <button
                  key={mode}
                  onClick={() => setFilterMode(mode)}
                  className={`flex-1 rounded px-2 py-1 text-[11px] font-medium transition-colors ${
                    filterMode === mode
                      ? 'bg-white/[0.09] text-zinc-100'
                      : 'text-zinc-500 hover:bg-white/[0.04] hover:text-zinc-300'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex-1 overflow-y-auto p-2 space-y-1">
            {filteredTasks.length === 0 ? (
              <div className="px-3 py-8 text-center text-xs text-zinc-500">
                No tasks match your filter.
              </div>
            ) : (
              filteredTasks.map((t) => {
                const active = t.task_id === taskId;
                const mean = t.latest_mean ?? t.p0_mean;
                return (
                  <button
                    key={t.task_id}
                    onClick={() => setTaskId(t.task_id)}
                    className={`w-full rounded-lg border px-3 py-2.5 text-left transition-all ${
                      active
                        ? 'border-indigo-500/40 bg-[#151722]'
                        : 'border-transparent hover:bg-white/[0.04]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-[12px] font-medium text-zinc-100">
                        {t.task_id}
                      </span>
                      <span className="shrink-0 rounded bg-white/[0.07] px-1.5 py-0.5 font-mono text-[10px] text-indigo-300 tabular-nums">
                        k*={t.k_star}
                      </span>
                    </div>
                    <div className="mt-1 truncate text-[11.5px] text-zinc-400">{t.title}</div>
                    <div className="mt-2 flex items-center justify-between font-mono text-[10.5px] text-zinc-500 tabular-nums">
                      <div className="flex items-center gap-2">
                        {t.parent_task_id && (
                          <span className="text-violet-400">↳ evolved</span>
                        )}
                        <span>{t.solver_trace_count} traces</span>
                      </div>
                      <span
                        className={
                          mean !== null && mean >= 0.75
                            ? 'text-emerald-400'
                            : mean !== null && mean >= 0.25
                              ? 'text-amber-300'
                              : 'text-zinc-400'
                        }
                      >
                        {mean !== null ? mean.toFixed(3) : '—'}
                      </span>
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </aside>

        {/* Right Main Area */}
        <main className="flex flex-1 min-w-0 flex-col bg-[#0d0e12]">
          {taskDetail ? (
            <>
              {/* Compact Task Context Header */}
              <div className="flex shrink-0 items-center justify-between border-b border-white/[0.07] bg-[#0f1016] px-5 py-2.5">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <h2 className="truncate text-[14px] font-semibold text-zinc-100">
                      {taskDetail.title}
                    </h2>
                    <span className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10.5px] text-zinc-400">
                      {taskDetail.task_id}
                    </span>
                  </div>
                </div>

                <div className="flex items-center gap-3 font-mono text-[11.5px] text-zinc-400 tabular-nums shrink-0">
                  <span>
                    prefix <strong className="text-indigo-300">k*={taskDetail.k_star}</strong>
                    {taskDetail.n_steps > 0 ? ` / ${taskDetail.n_steps}` : ''}
                  </span>
                  <span className="text-zinc-700">·</span>
                  <span>
                    p0:{' '}
                    <strong className="text-zinc-200">
                      {taskDetail.p0_mean !== null ? taskDetail.p0_mean.toFixed(2) : '—'}
                    </strong>
                  </span>
                  <span className="text-zinc-700">·</span>
                  <span>
                    latest:{' '}
                    <strong className="text-emerald-300">
                      {taskDetail.latest_mean !== null ? taskDetail.latest_mean.toFixed(3) : '—'}
                    </strong>
                  </span>
                </div>
              </div>

              {/* Active View */}
              <div className="flex-1 min-h-0">
                {activeTab === 'task' && <TaskExplorerView runId={runId} task={taskDetail} />}
                {activeTab === 'trace' && (
                  <TraceReplayView
                    runId={runId}
                    task={taskDetail}
                    selectedTraceId={selectedTraceId}
                    onSelectTrace={setSelectedTraceId}
                  />
                )}
                {activeTab === 'evolution' && (
                  <EvolutionDiffView
                    runId={runId}
                    taskId={taskDetail.task_id}
                    onSelectTask={setTaskId}
                  />
                )}
                {activeTab === 'charts' && overview && (
                  <ExperimentChartsView
                    task={taskDetail}
                    budget={overview.budget}
                    onOpenTrace={handleOpenTraceFromChart}
                  />
                )}
              </div>
            </>
          ) : (
            <div className="flex flex-1 flex-col items-center justify-center gap-2 text-center">
              <div className="font-mono text-sm text-zinc-300">rewind / explorer</div>
              <p className="max-w-sm text-xs text-zinc-500">
                Select a run and task from the sidebar, or start the server with{' '}
                <code className="rounded bg-white/[0.06] px-1.5 py-0.5 text-zinc-300">--demo</code>{' '}
                to inspect a sample REWIND experiment.
              </p>
            </div>
          )}
        </main>
      </div>

      {/* Keyboard Shortcuts Modal */}
      {showShortcuts && (
        <div
          onClick={() => setShowShortcuts(false)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-xs"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-96 rounded-xl border border-white/[0.1] bg-[#12131a] p-5 shadow-2xl"
          >
            <div className="mb-3 flex items-center justify-between">
              <span className="text-sm font-semibold text-zinc-100">Keyboard Shortcuts</span>
              <button
                onClick={() => setShowShortcuts(false)}
                className="rounded p-1 text-zinc-500 hover:bg-white/[0.06] hover:text-zinc-200"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="space-y-2 text-xs">
              {[
                ['1 / 2 / 3 / 4', 'Switch between the 4 workspace views'],
                ['j / k', 'Next / previous task in sidebar'],
                ['/', 'Focus task search'],
                ['← / → or [ / ]', 'Previous / next event in trace replay'],
                ['Space', 'Play / pause trace documentary'],
                ['e', 'Toggle Errors-only filter in trace'],
                ['?', 'Toggle shortcuts help'],
              ].map(([key, desc]) => (
                <div key={key} className="flex items-center justify-between py-1">
                  <span className="text-zinc-400">{desc}</span>
                  <kbd className="rounded border border-white/[0.1] bg-[#09090b] px-2 py-0.5 font-mono text-[11px] text-zinc-200">
                    {key}
                  </kbd>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
