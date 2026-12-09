import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BarChart3, CornerDownRight, FileText, GitCompareArrows, GitMerge, Keyboard, Link2, Moon, PlaySquare, RefreshCw, Search, Sun, Target, X,
} from 'lucide-react';
import { api } from './api';
import { CalibrationView } from './components/CalibrationView';
import { CompareView } from './components/CompareView';
import { EvolutionView } from './components/EvolutionView';
import { FilesView } from './components/FilesView';
import { OverviewView } from './components/OverviewView';
import { TraceView } from './components/TraceView';
import { Badge, Delta, Empty, Kbd, Loading, cx } from './components/ui';
import { BAND_HI, BAND_LO, f2, scoreOf, zoneOf, ZONE_VAR } from './lib/format';
import { useRoute } from './lib/route';
import { useTheme } from './lib/theme';
import type { RunMetrics, RunOverview, RunSummary, TabId, TaskDetail, TaskSummary } from './types';

const TABS: { id: TabId; label: string; icon: typeof FileText; needsTask: boolean }[] = [
  { id: 'overview', label: '总览', icon: BarChart3, needsTask: false },
  { id: 'calibration', label: '校准', icon: Target, needsTask: true },
  { id: 'files', label: '题目', icon: FileText, needsTask: true },
  { id: 'trace', label: '轨迹', icon: PlaySquare, needsTask: true },
  { id: 'evolution', label: '演化', icon: GitMerge, needsTask: true },
  { id: 'compare', label: '对比', icon: GitCompareArrows, needsTask: false },
];

type SortMode = 'order' | 'gain' | 'kstar' | 'p0';

/** A task's p0 → now on one 0..1 track, with the learnable band shaded. */
function MiniTrack({ p0, now }: { p0: number | null; now: number | null }) {
  const pos = (v: number) => `${Math.max(0, Math.min(1, v)) * 100}%`;
  const z = zoneOf(now);
  return (
    <div className="relative h-3 w-full rounded-full bg-line/[0.07]" title={`p0 ${f2(p0)} → 当前 ${f2(now)}`}>
      <div className="absolute inset-y-0 rounded-full bg-good/15" style={{ left: pos(BAND_LO), width: `${(BAND_HI - BAND_LO) * 100}%` }} />
      {p0 !== null && now !== null && (
        <div className="absolute top-1/2 h-px bg-faint" style={{ left: pos(Math.min(p0, now)), width: `${Math.abs(now - p0) * 100}%` }} />
      )}
      {p0 !== null && (
        <span className="absolute top-1/2 h-2 w-2 -translate-x-1/2 -translate-y-1/2 rounded-full border border-faint bg-panel" style={{ left: pos(p0) }} />
      )}
      {now !== null && (
        <span
          className="absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full"
          style={{ left: pos(now), background: z ? `rgb(${ZONE_VAR[z]})` : 'rgb(var(--c-faint))' }}
        />
      )}
    </div>
  );
}

export function App() {
  const [route, setRoute] = useRoute();
  const [theme, toggleTheme] = useTheme();
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [runsLoaded, setRunsLoaded] = useState(false);
  const [overview, setOverview] = useState<RunOverview | null>(null);
  const [metrics, setMetrics] = useState<RunMetrics | null>(null);
  const [task, setTask] = useState<TaskDetail | null>(null);
  const [search, setSearch] = useState('');
  const [filter, setFilter] = useState<'all' | 'rewound' | 'evolved'>('all');
  const [sort, setSort] = useState<SortMode>('order');
  const [live, setLive] = useState(false);
  const [help, setHelp] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const searchRef = useRef<HTMLInputElement | null>(null);
  const taskRef = useRef('');
  taskRef.current = route.task;

  const runId = route.run;
  const tab = route.tab;
  const needsTask = TABS.find((t) => t.id === tab)?.needsTask ?? false;
  const showSidebar = needsTask;

  const flash = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast(null), 1800);
  }, []);

  const loadRuns = useCallback(async () => {
    try {
      const list = await api.listRuns();
      setRuns(list);
      setRunsLoaded(true);
      setError(null);
    } catch (e) {
      setRunsLoaded(true);
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  const loadOverview = useCallback(async (id: string) => {
    try {
      const [o, m] = await Promise.all([api.getOverview(id), api.getMetrics(id)]);
      setOverview(o);
      setMetrics(m);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  const loadTask = useCallback(async (rid: string, tid: string) => {
    try {
      setTask(await api.getTask(rid, tid));
      setError(null);
    } catch (e) {
      setTask(null);
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    void loadRuns();
  }, [loadRuns]);

  // Pick a default run once the list is known (replace, so Back does not trap the user).
  useEffect(() => {
    if (!runs.length) return;
    if (!runId || !runs.some((r) => r.run_id === runId)) setRoute({ run: runs[0].run_id }, true);
  }, [runs, runId, setRoute]);

  useEffect(() => {
    if (tab === 'compare' && runs.length > 1 && runId && !route.vs) {
      setRoute({ vs: (runs.find((r) => r.run_id !== runId) ?? runs[0]).run_id }, true);
    }
  }, [tab, runs, runId, route.vs, setRoute]);

  useEffect(() => {
    setOverview(null);
    setMetrics(null);
    setTask(null);
    if (runId) void loadOverview(runId);
  }, [runId, loadOverview]);

  // Default task once the overview arrives: prefer an evolved task that has solver traces.
  useEffect(() => {
    if (!overview) return;
    if (route.task && overview.tasks.some((t) => t.task_id === route.task)) return;
    const pick =
      overview.tasks.find((t) => t.parent_task_id && t.solver_trace_count > 0) ?? overview.tasks[0];
    if (pick) setRoute({ task: pick.task_id }, true);
  }, [overview, route.task, setRoute]);

  useEffect(() => {
    if (runId && route.task) void loadTask(runId, route.task);
    else setTask(null);
  }, [runId, route.task, loadTask]);

  useEffect(() => {
    if (!runId) return;
    const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/stream`);
    es.addEventListener('connected', () => setLive(true));
    es.addEventListener('run_updated', () => {
      void loadOverview(runId);
      if (taskRef.current) void loadTask(runId, taskRef.current);
    });
    es.onerror = () => setLive(false);
    return () => {
      es.close();
      setLive(false);
    };
  }, [runId, loadOverview, loadTask]);

  const tasks = useMemo(() => {
    if (!overview) return [] as TaskSummary[];
    const q = search.trim().toLowerCase();
    const gain = (t: TaskSummary) => (t.p0_mean !== null && scoreOf(t) !== null ? scoreOf(t)! - t.p0_mean : -Infinity);
    return overview.tasks
      .filter((t) => (filter === 'rewound' ? t.initial_k_star > 0 : filter === 'evolved' ? Boolean(t.parent_task_id) : true))
      .filter((t) => !q || `${t.task_id} ${t.title} ${t.task_category}`.toLowerCase().includes(q))
      .sort((a, b) =>
        sort === 'gain' ? gain(b) - gain(a) : sort === 'kstar' ? b.k_star - a.k_star : sort === 'p0' ? (a.p0_mean ?? 2) - (b.p0_mean ?? 2) : 0
      );
  }, [overview, search, filter, sort]);

  const goTab = (id: TabId) => setRoute({ tab: id });
  const openTask = (id: string, to: TabId = 'calibration') => setRoute({ task: id, tab: to, trace: '' });
  const openTrace = (id: string) => setRoute({ trace: id, tab: 'trace' });

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target;
      if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement || el instanceof HTMLSelectElement) {
        if (e.key === 'Escape') el.blur();
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === '/') {
        e.preventDefault();
        searchRef.current?.focus();
      } else if (e.key === '?') {
        setHelp((v) => !v);
      } else if (e.key === 'Escape') {
        setHelp(false);
      } else if (e.key === 't') {
        toggleTheme();
      } else if (/^[1-6]$/.test(e.key)) {
        goTab(TABS[Number(e.key) - 1].id);
      } else if ((e.key === 'j' || e.key === 'k') && showSidebar && tasks.length) {
        const i = tasks.findIndex((t) => t.task_id === route.task);
        const n = e.key === 'j' ? Math.min(tasks.length - 1, i + 1) : Math.max(0, i - 1);
        setRoute({ task: tasks[n].task_id, trace: '' });
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tasks, route.task, showSidebar, toggleTheme]);

  const copyLink = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      flash('链接已复制，别人打开能看到同一个视图');
    } catch {
      flash('浏览器不允许写剪贴板，请手动复制地址栏');
    }
  };

  const refresh = () => {
    void loadRuns();
    if (runId) void loadOverview(runId);
    if (runId && route.task) void loadTask(runId, route.task);
  };

  const run = runs.find((r) => r.run_id === runId);
  const now = task ? scoreOf(task) : null;

  return (
    <div className="flex h-screen w-screen flex-col bg-bg text-fg">
      <header className="flex shrink-0 flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-line/10 bg-panel px-4 py-2 lg:h-14 lg:flex-nowrap lg:py-0">
        <div className="flex min-w-0 items-center gap-3">
          <div className="flex items-center gap-2">
            <span className="grid h-7 w-7 place-items-center rounded-lg bg-accent text-white">
              <CornerDownRight className="h-4 w-4" style={{ transform: 'scaleX(-1)' }} />
            </span>
            <span className="text-[15px] font-semibold tracking-tight">Rewind</span>
          </div>
          <select
            value={runId}
            onChange={(e) => setRoute({ run: e.target.value, task: '', trace: '' })}
            aria-label="选择 run"
            className="max-w-[320px] truncate rounded-md border border-line/10 bg-panel px-2.5 py-1.5 text-sm focus:border-accent/50 focus:outline-none"
          >
            {runs.length === 0 ? <option value="">没有 run</option> : runs.map((r) => (
              <option key={r.run_id} value={r.run_id}>{r.condition} · {r.run_id}</option>
            ))}
          </select>
          <span
            className={cx('inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs', live ? 'border-good/30 bg-good/10 text-good' : 'border-line/10 text-faint')}
            title={live ? '实时连接中：run 目录有新数据会自动刷新' : '没有实时连接'}
          >
            <span className={cx('h-1.5 w-1.5 rounded-full', live ? 'animate-pulse bg-good' : 'bg-faint')} />
            实时
          </span>
        </div>

        <nav className="scroll-thin order-last flex w-full items-center gap-0.5 overflow-x-auto rounded-lg border border-line/10 bg-raised p-0.5 lg:order-none lg:w-auto">
          {TABS.map((t, i) => {
            const Icon = t.icon;
            const on = tab === t.id;
            return (
              <button
                key={t.id}
                onClick={() => goTab(t.id)}
                className={cx(
                  'inline-flex items-center gap-1.5 whitespace-nowrap rounded-md px-3 py-1.5 text-[13px] font-medium transition-colors',
                  on ? 'bg-panel text-fg shadow-sm' : 'text-muted hover:text-fg'
                )}
                title={`${t.label}（${i + 1}）`}
              >
                <Icon className={cx('h-4 w-4', on ? 'text-accent' : 'text-faint')} />
                {t.label}
              </button>
            );
          })}
        </nav>

        <div className="flex items-center gap-1.5">
          <button className="btn" onClick={copyLink} title="复制当前视图的链接">
            <Link2 className="h-3.5 w-3.5" />
            <span className="hidden lg:inline">链接</span>
          </button>
          <button className="btn px-2" onClick={refresh} title="刷新">
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
          <button className="btn px-2" onClick={toggleTheme} title="切换明暗主题（t）">
            {theme === 'dark' ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
          </button>
          <button className="btn px-2" onClick={() => setHelp((v) => !v)} title="快捷键（?）">
            <Keyboard className="h-3.5 w-3.5" />
          </button>
        </div>
      </header>

      {error && (
        <div className="flex items-center justify-between gap-3 border-b border-bad/30 bg-bad/10 px-4 py-1.5 text-xs text-bad">
          <span className="truncate">{error}</span>
          <button onClick={() => setError(null)} aria-label="关闭"><X className="h-3.5 w-3.5" /></button>
        </div>
      )}

      <div className="flex min-h-0 flex-1">
        {showSidebar && (
          <aside className="hidden w-[300px] shrink-0 flex-col border-r border-line/10 bg-panel lg:flex">
            <div className="space-y-2 border-b border-line/10 p-3">
              <div className="relative">
                <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-faint" />
                <input
                  ref={searchRef}
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder="筛选题目（按 / 聚焦）"
                  className="w-full rounded-md border border-line/10 bg-panel py-1.5 pl-8 pr-3 text-sm placeholder:text-faint focus:border-accent/50 focus:outline-none"
                />
              </div>
              <div className="flex items-center gap-1">
                {([['all', '全部'], ['rewound', 'k*>0'], ['evolved', '演化']] as const).map(([m, l]) => (
                  <button
                    key={m}
                    onClick={() => setFilter(m)}
                    className={cx('flex-1 rounded px-2 py-1 text-xs font-medium transition-colors', filter === m ? 'bg-accent/10 text-accent' : 'text-muted hover:bg-line/[0.05] hover:text-fg')}
                  >
                    {l}
                  </button>
                ))}
              </div>
              <div className="flex items-center justify-between text-xs text-muted">
                <span className="num">{tasks.length} / {overview?.tasks.length ?? 0} 道</span>
                <select
                  value={sort}
                  onChange={(e) => setSort(e.target.value as SortMode)}
                  className="rounded border border-line/10 bg-panel px-1.5 py-0.5 text-xs focus:outline-none"
                  aria-label="排序"
                >
                  <option value="order">默认顺序</option>
                  <option value="gain">按提升</option>
                  <option value="kstar">按 k*</option>
                  <option value="p0">按 p0（最难优先）</option>
                </select>
              </div>
            </div>
            <div className="scroll-thin flex-1 space-y-1 overflow-y-auto p-2">
              {!overview ? <Loading /> : tasks.length === 0 ? <Empty className="py-10">没有匹配的题目。</Empty> : tasks.map((t) => {
                const on = t.task_id === route.task;
                const s = scoreOf(t);
                return (
                  <button
                    key={t.task_id}
                    onClick={() => setRoute({ task: t.task_id, trace: '' })}
                    className={cx('w-full rounded-lg border px-3 py-2.5 text-left transition-colors', on ? 'border-accent/40 bg-accent/[0.07]' : 'border-transparent hover:bg-line/[0.04]')}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="flex min-w-0 items-center gap-1.5">
                        {t.parent_task_id && <CornerDownRight className="h-3.5 w-3.5 shrink-0 text-violet" />}
                        <span className="num truncate text-[13px] font-semibold">{t.task_id}</span>
                      </span>
                      <span className="num shrink-0 rounded bg-raised px-1.5 py-0.5 text-[11px] text-muted">
                        k*={t.initial_k_star !== t.k_star ? `${t.initial_k_star}→${t.k_star}` : t.k_star}
                      </span>
                    </div>
                    <div className="mt-0.5 truncate text-xs text-muted">{t.title}</div>
                    <div className="mt-2"><MiniTrack p0={t.p0_mean} now={s} /></div>
                    <div className="num mt-1.5 flex justify-between text-[11px] text-faint">
                      <span>p0 {f2(t.p0_mean)} → {f2(s)}</span>
                      <span>{t.solver_trace_count} 条轨迹{t.error_count ? <span className="text-bad"> · {t.error_count} 错</span> : null}</span>
                    </div>
                  </button>
                );
              })}
            </div>
          </aside>
        )}

        <main className="flex min-w-0 flex-1 flex-col bg-bg">
          {showSidebar && overview && (
            <div className="flex shrink-0 items-center gap-2 border-b border-line/10 bg-panel px-4 py-2 lg:hidden">
              <span className="text-xs text-muted">题目</span>
              <select
                value={route.task}
                onChange={(e) => setRoute({ task: e.target.value, trace: '' })}
                aria-label="选择题目"
                className="min-w-0 flex-1 rounded-md border border-line/10 bg-panel px-2.5 py-1.5 text-sm focus:border-accent/50 focus:outline-none"
              >
                {overview.tasks.map((t) => (
                  <option key={t.task_id} value={t.task_id}>
                    {t.task_id} · k*={t.k_star}
                  </option>
                ))}
              </select>
            </div>
          )}
          {tab === 'overview' ? (
            overview ? (
              <OverviewView run={run} overview={overview} metrics={metrics} theme={theme} onOpenTask={(id) => openTask(id)} />
            ) : runsLoaded && runs.length === 0 ? (
              <NoRuns />
            ) : (
              <Loading />
            )
          ) : tab === 'compare' ? (
            <CompareView runs={runs} a={runId} b={route.vs} theme={theme} onChange={(p) => setRoute(p)} />
          ) : !task ? (
            runsLoaded && runs.length === 0 ? <NoRuns /> : <Loading label="读取题目…" />
          ) : (
            <>
              <div className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-line/10 bg-panel px-5 py-3">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <h2 className="truncate text-[15px] font-semibold">{task.title}</h2>
                    <span className="num rounded bg-raised px-1.5 py-0.5 text-[11px] text-muted">{task.task_id}</span>
                    {task.parent_task_id && <Badge tone="violet">演化自 {task.parent_task_id}</Badge>}
                  </div>
                  <div className="mt-0.5 text-xs text-muted">{task.task_category} · {task.n_steps || '?'} 个 oracle 步骤 · {task.startable_k.length} 个可起跑点</div>
                </div>
                <div className="num flex items-center gap-4 text-sm">
                  <span className="text-muted" title={task.initial_k_star !== task.k_star ? `校准得到 k*=${task.initial_k_star}，训练中已回退到 ${task.k_star}` : undefined}>
                    k* {task.initial_k_star !== task.k_star && <span className="text-faint">{task.initial_k_star} → </span>}
                    <b className="text-fg">{task.k_star}</b>
                    {task.n_steps > 0 && <span className="text-faint"> / {task.n_steps}</span>}
                  </span>
                  <span className="text-muted">p0 <b className="text-fg">{f2(task.p0_mean)}</b></span>
                  <span className="text-muted">当前 <b className="text-fg">{f2(now)}</b></span>
                  <Delta value={task.p0_mean !== null && now !== null ? now - task.p0_mean : null} />
                </div>
              </div>
              <div className="min-h-0 flex-1">
                {tab === 'calibration' && <CalibrationView task={task} theme={theme} onOpenTrace={openTrace} />}
                {tab === 'files' && <FilesView runId={runId} task={task} />}
                {tab === 'trace' && <TraceView runId={runId} task={task} selectedTraceId={route.trace || null} onSelectTrace={(id) => setRoute({ trace: id }, true)} />}
                {tab === 'evolution' && <EvolutionView runId={runId} taskId={task.task_id} onSelectTask={(id) => setRoute({ task: id, trace: '' })} />}
              </div>
            </>
          )}
        </main>
      </div>

      {toast && (
        <div className="rise fixed bottom-5 left-1/2 z-50 -translate-x-1/2 rounded-lg bg-fg px-4 py-2 text-sm text-bg shadow-lg">{toast}</div>
      )}

      {help && (
        <div onClick={() => setHelp(false)} className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 backdrop-blur-[2px]">
          <div onClick={(e) => e.stopPropagation()} className="panel w-[420px] p-5 shadow-2xl">
            <div className="mb-3 flex items-center justify-between">
              <span className="text-sm font-semibold">快捷键</span>
              <button onClick={() => setHelp(false)} className="rounded p-1 text-faint hover:text-fg" aria-label="关闭"><X className="h-4 w-4" /></button>
            </div>
            <div className="space-y-2 text-sm">
              {[
                ['1 – 6', '切换总览 / 校准 / 题目 / 轨迹 / 演化 / 对比'],
                ['j / k', '下一道 / 上一道题'],
                ['/', '聚焦题目筛选'],
                ['← →', '校准页：切换 k；轨迹页：上一步 / 下一步'],
                ['空格', '轨迹页：播放 / 暂停'],
                ['e', '轨迹页：只看错误'],
                ['t', '切换明暗主题'],
                ['?', '显示 / 隐藏本帮助'],
              ].map(([k, d]) => (
                <div key={k} className="flex items-center justify-between gap-4">
                  <span className="text-muted">{d}</span>
                  <Kbd>{k}</Kbd>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function NoRuns() {
  return (
    <Empty className="m-auto max-w-md">
      <div className="text-base font-semibold text-fg">没有找到任何 run</div>
      <p>
        启动服务时用 <code className="rounded bg-raised px-1.5 py-0.5 text-xs">--runs-dir</code> 指向实验输出目录，
        或加 <code className="rounded bg-raised px-1.5 py-0.5 text-xs">--demo</code> 生成一份示例数据。
      </p>
    </Empty>
  );
}
