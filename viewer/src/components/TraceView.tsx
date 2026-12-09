import { memo, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle, Bot, Brain, Check, CheckCircle2, ChevronDown, ChevronLeft, ChevronRight, Copy, Pause, Play,
  Search, Terminal, User, Wrench,
} from 'lucide-react';
import { api } from '../api';
import type { TaskDetail, TraceDetail, TraceEvent, TraceSummary } from '../types';
import { duration, f2, f3, mean, rewardClass, zoneOf, ZONE_BG, ZONE_VAR } from '../lib/format';
import { Badge, Empty, Loading, cx } from './ui';

interface Props {
  runId: string;
  task: TaskDetail;
  selectedTraceId: string | null;
  onSelectTrace: (traceId: string) => void;
}

const KIND_META: Record<TraceEvent['kind'], { label: string; color: string; icon: typeof Brain }> = {
  user: { label: '提示', color: 'var(--c-faint)', icon: User },
  thinking: { label: '思考', color: 'var(--c-violet)', icon: Brain },
  assistant: { label: '回答', color: 'var(--c-accent)', icon: Bot },
  tool_call: { label: '工具调用', color: 'var(--c-info)', icon: Wrench },
  tool_result: { label: '工具输出', color: 'var(--c-good)', icon: Terminal },
  verifier: { label: '验证器', color: 'var(--c-warn)', icon: CheckCircle2 },
};

function colorOf(ev: TraceEvent): string {
  return ev.is_error ? 'var(--c-bad)' : KIND_META[ev.kind].color;
}

const FOLD_LINES = 16;

const EventCard = memo(function EventCard({
  event,
  active,
  open,
  nested,
  onToggle,
  onSelect,
}: {
  event: TraceEvent;
  active: boolean;
  open: boolean;
  nested: boolean;
  onToggle: () => void;
  onSelect: () => void;
}) {
  const [copied, setCopied] = useState(false);
  const [all, setAll] = useState(false);
  const meta = KIND_META[event.kind];
  const Icon = event.is_error ? AlertCircle : meta.icon;
  const lines = useMemo(() => (event.content || '').split('\n'), [event.content]);
  const long = lines.length > FOLD_LINES && !all;
  const text = long ? lines.slice(0, FOLD_LINES).join('\n') : event.content;

  const copy = async (e: React.MouseEvent) => {
    e.stopPropagation();
    await navigator.clipboard.writeText(event.content || '');
    setCopied(true);
    setTimeout(() => setCopied(false), 1300);
  };

  const body =
    event.kind === 'thinking' ? (
      <div className="whitespace-pre-wrap rounded-md bg-violet/[0.07] px-3 py-2 text-[13px] leading-relaxed text-fg/90">{text}</div>
    ) : event.kind === 'tool_call' ? (
      <div className="space-y-2">
        {event.command && (
          <pre className="overflow-x-auto rounded-md border border-line/10 bg-raised px-3 py-2.5 text-[12.5px] leading-relaxed text-info">
            <span className="select-none text-faint">$ </span>
            {event.command}
          </pre>
        )}
        {event.arguments !== undefined &&
          !(typeof event.arguments === 'object' && event.arguments !== null && Object.keys(event.arguments as object).length === 1 && 'command' in (event.arguments as object)) && (
            <pre className="overflow-x-auto rounded-md border border-line/10 bg-raised px-3 py-2.5 text-xs text-muted">{JSON.stringify(event.arguments, null, 2)}</pre>
          )}
      </div>
    ) : event.kind === 'tool_result' || event.kind === 'verifier' ? (
      <pre
        className={cx(
          'overflow-x-auto whitespace-pre-wrap rounded-md border px-3 py-2.5 text-[12.5px] leading-relaxed',
          event.is_error ? 'border-bad/25 bg-bad/[0.06] text-bad' : 'border-line/10 bg-raised text-fg/85'
        )}
      >
        {text || '（空输出）'}
      </pre>
    ) : (
      <div className="whitespace-pre-wrap text-[13.5px] leading-relaxed">{text}</div>
    );

  return (
    <div
      onClick={onSelect}
      className={cx(
        'relative rounded-lg border bg-panel transition-colors',
        nested && 'ml-6',
        active ? 'border-accent/60 ring-2 ring-accent/15' : event.is_error ? 'border-bad/35' : 'border-line/10 hover:border-line/25'
      )}
      style={{ borderLeftWidth: 3, borderLeftColor: `rgb(${colorOf(event)})` }}
    >
      {nested && <span className="absolute -left-[18px] top-0 h-5 w-4 rounded-bl-lg border-b border-l border-line/20" />}
      <div
        onClick={(e) => {
          e.stopPropagation();
          onSelect();
          onToggle();
        }}
        className="flex cursor-pointer items-center justify-between gap-3 px-3.5 py-2"
      >
        <div className="flex min-w-0 items-center gap-2.5">
          <span className="num w-7 shrink-0 text-[11px] text-faint">#{event.index}</span>
          <Icon className="h-4 w-4 shrink-0" style={{ color: `rgb(${colorOf(event)})` }} />
          <span className="truncate text-[13px] font-medium">{event.title}</span>
          {event.is_error && <Badge tone="bad">错误</Badge>}
        </div>
        <div className="flex shrink-0 items-center gap-1">
          {event.content && (
            <button onClick={copy} title="复制内容" className="rounded p-1 text-faint hover:bg-line/[0.07] hover:text-fg">
              {copied ? <Check className="h-3.5 w-3.5 text-good" /> : <Copy className="h-3.5 w-3.5" />}
            </button>
          )}
          <ChevronDown className={cx('h-4 w-4 text-faint transition-transform', !open && '-rotate-90')} />
        </div>
      </div>
      {open && (
        <div className="border-t border-line/[0.07] px-3.5 py-3">
          {body}
          {lines.length > FOLD_LINES && (
            <button
              onClick={(e) => {
                e.stopPropagation();
                setAll((v) => !v);
              }}
              className="mt-2 text-xs font-medium text-accent hover:underline"
            >
              {all ? '收起' : `展开全部 ${lines.length} 行`}
            </button>
          )}
        </div>
      )}
    </div>
  );
});

export function TraceView({ runId, task, selectedTraceId, onSelectTrace }: Props) {
  const [trace, setTrace] = useState<TraceDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [errorsOnly, setErrorsOnly] = useState(false);
  const [hideThinking, setHideThinking] = useState(false);
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [closed, setClosed] = useState<Set<number>>(new Set());
  const activeRef = useRef<HTMLDivElement | null>(null);

  const traceId = selectedTraceId ?? task.traces.find((t) => t.role === 'solver')?.trace_id ?? task.traces[0]?.trace_id ?? null;

  useEffect(() => {
    if (!traceId) {
      setTrace(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    setPlaying(false);
    api
      .getTrace(runId, traceId)
      .then((d) => {
        if (cancelled) return;
        setTrace(d);
        setActiveIndex(0);
        setClosed(new Set());
      })
      .catch((e: Error) => {
        if (!cancelled) {
          setTrace(null);
          setError(e.message);
        }
      })
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [runId, traceId]);

  const events = useMemo(() => {
    if (!trace) return [];
    const q = query.trim().toLowerCase();
    return trace.events.filter((ev) => {
      if (errorsOnly && !ev.is_error) return false;
      if (hideThinking && ev.kind === 'thinking') return false;
      if (!q) return true;
      return `${ev.title} ${ev.content ?? ''} ${ev.tool_name ?? ''}`.toLowerCase().includes(q);
    });
  }, [trace, errorsOnly, hideThinking, query]);

  useEffect(() => {
    if (events.length && activeIndex >= events.length) setActiveIndex(events.length - 1);
  }, [events.length, activeIndex]);

  useEffect(() => {
    if (!playing || !events.length) return;
    const id = window.setInterval(() => {
      setActiveIndex((i) => {
        if (i >= events.length - 1) {
          setPlaying(false);
          return i;
        }
        return i + 1;
      });
    }, 1100);
    return () => window.clearInterval(id);
  }, [playing, events.length]);

  useEffect(() => {
    activeRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, [activeIndex]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === 'ArrowRight' || e.key === ']') {
        e.preventDefault();
        setActiveIndex((i) => Math.min(events.length - 1, i + 1));
      } else if (e.key === 'ArrowLeft' || e.key === '[') {
        e.preventDefault();
        setActiveIndex((i) => Math.max(0, i - 1));
      } else if (e.key === 'e') {
        e.preventDefault();
        setErrorsOnly((v) => !v);
      } else if (e.key === ' ') {
        e.preventDefault();
        setPlaying((p) => !p);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [events.length]);

  const nextError = () => {
    const after = events.findIndex((e, i) => i > activeIndex && e.is_error);
    const first = events.findIndex((e) => e.is_error);
    const target = after !== -1 ? after : first;
    if (target !== -1) setActiveIndex(target);
  };

  const solverGroups = useMemo(() => {
    const byK = new Map<number, TraceSummary[]>();
    task.traces.filter((t) => t.role === 'solver').forEach((t) => {
      const k = t.k_used ?? -1;
      byK.set(k, [...(byK.get(k) ?? []), t]);
    });
    return [...byK.entries()].sort((a, b) => a[0] - b[0]);
  }, [task.traces]);
  const proposers = task.traces.filter((t) => t.role === 'proposer');

  const toggle = (idx: number) =>
    setClosed((prev) => {
      const next = new Set(prev);
      if (next.has(idx)) next.delete(idx);
      else next.add(idx);
      return next;
    });

  const row = (t: TraceSummary) => {
    const on = t.trace_id === traceId;
    const z = zoneOf(t.reward);
    return (
      <button
        key={t.trace_id}
        onClick={() => onSelectTrace(t.trace_id)}
        className={cx(
          'flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-[13px] transition-colors',
          on ? 'bg-accent/10 text-fg' : 'text-muted hover:bg-line/[0.05] hover:text-fg'
        )}
      >
        <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: z ? `rgb(${ZONE_VAR[z]})` : 'rgb(var(--c-faint))' }} />
        <span className="min-w-0 flex-1 truncate">{t.label.replace(/^Proposer\s*·\s*/i, '')}</span>
        {t.error_count > 0 && <span className="num text-[11px] text-bad" title="包含错误输出">{t.error_count}!</span>}
        <span className={cx('num w-10 shrink-0 text-right text-xs font-semibold', rewardClass(t.reward))}>{t.reward === null ? '—' : t.reward.toFixed(2)}</span>
      </button>
    );
  };

  return (
    <div className="flex h-full min-h-0">
      <aside className="scroll-thin w-72 shrink-0 overflow-y-auto border-r border-line/10 bg-panel p-3">
        {task.traces.length === 0 ? (
          <div className="px-2 py-6 text-sm text-muted">这道题还没有记录轨迹。</div>
        ) : (
          <>
            {solverGroups.map(([k, list]) => (
              <div key={k} className="mb-3">
                <div className="mb-1 flex items-baseline justify-between px-2">
                  <span className="text-xs font-semibold">
                    {k < 0 ? 'Solver（未标 k）' : `Solver · k = ${k}`}
                    {task.calibration?.k_star === k && <span className="ml-1.5 text-good">k*</span>}
                  </span>
                  <span className="num text-[11px] text-faint">
                    均值 {f2(mean(list.map((t) => t.reward)))} · n={list.length}
                  </span>
                </div>
                {list.map(row)}
              </div>
            ))}
            {proposers.length > 0 && (
              <div className="mb-3">
                <div className="mb-1 px-2 text-xs font-semibold text-violet">Proposer（出题）</div>
                {proposers.map(row)}
              </div>
            )}
          </>
        )}
      </aside>

      <section className="flex min-w-0 flex-1 flex-col bg-bg">
        {loading ? (
          <Loading label="读取轨迹…" />
        ) : error ? (
          <Empty>
            <span className="text-bad">读取失败</span>
            <span className="text-xs">{error}</span>
          </Empty>
        ) : !trace ? (
          <Empty>从左侧选一条 rollout 回放。</Empty>
        ) : (
          <>
            <div className="shrink-0 space-y-3 border-b border-line/10 bg-panel px-5 py-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge tone={trace.role === 'proposer' ? 'violet' : 'info'}>{trace.role === 'proposer' ? 'Proposer' : 'Solver'}</Badge>
                    <span className="text-[15px] font-semibold">{trace.label}</span>
                    <span className="num rounded bg-raised px-1.5 py-0.5 text-[11px] text-muted">{trace.model}</span>
                  </div>
                  <div className="num mt-1 flex flex-wrap gap-x-3 text-xs text-muted">
                    <span>{trace.event_count} 个事件</span>
                    <span>{duration(trace.duration_s)}</span>
                    {trace.tests_total > 0 && <span>{trace.tests_passed}/{trace.tests_total} 个测试通过</span>}
                    {trace.error_count > 0 && <span className="text-bad">{trace.error_count} 处错误</span>}
                  </div>
                </div>
                {trace.reward !== null && (
                  <div className={cx('num rounded-lg border px-3.5 py-1.5 text-xl font-semibold', zoneOf(trace.reward) ? ZONE_BG[zoneOf(trace.reward)!] : '')}>
                    {f3(trace.reward)}
                    {trace.tests_total > 0 && (
                      <div className="mt-1 h-1 w-24 overflow-hidden rounded-full bg-line/15">
                        <div className="h-full rounded-full bg-current" style={{ width: `${(trace.tests_passed / trace.tests_total) * 100}%` }} />
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* minimap: one tick per event, so you can see where it went wrong at a glance */}
              {events.length > 0 && (
                <div>
                  <div className="flex h-6 items-stretch gap-[2px]">
                    {events.map((ev, i) => (
                      <button
                        key={ev.index}
                        onClick={() => setActiveIndex(i)}
                        title={`#${ev.index} ${KIND_META[ev.kind].label}${ev.is_error ? ' · 错误' : ''} · ${ev.title}`}
                        className="min-w-[3px] flex-1 rounded-sm transition-all"
                        style={{
                          background: `rgb(${colorOf(ev)} / ${i === activeIndex ? 1 : ev.is_error ? 0.9 : 0.4})`,
                          transform: i === activeIndex ? 'scaleY(1.25)' : undefined,
                        }}
                      />
                    ))}
                  </div>
                  <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-muted">
                    {(Object.keys(KIND_META) as TraceEvent['kind'][]).map((k) => (
                      <span key={k} className="inline-flex items-center gap-1">
                        <span className="h-2 w-2 rounded-sm" style={{ background: `rgb(${KIND_META[k].color})` }} />
                        {KIND_META[k].label}
                      </span>
                    ))}
                    <span className="inline-flex items-center gap-1">
                      <span className="h-2 w-2 rounded-sm bg-bad" />
                      错误
                    </span>
                  </div>
                </div>
              )}

              <div className="flex flex-wrap items-center gap-2">
                <div className="flex items-center gap-1">
                  <button className="btn px-1.5" onClick={() => setActiveIndex((i) => Math.max(0, i - 1))} disabled={activeIndex === 0} title="上一步（←）">
                    <ChevronLeft className="h-3.5 w-3.5" />
                  </button>
                  <button className={cx('btn', playing && 'btn-on')} onClick={() => setPlaying((p) => !p)} title="播放 / 暂停（空格）">
                    {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                    {playing ? '暂停' : '播放'}
                  </button>
                  <button className="btn px-1.5" onClick={() => setActiveIndex((i) => Math.min(events.length - 1, i + 1))} disabled={activeIndex >= events.length - 1} title="下一步（→）">
                    <ChevronRight className="h-3.5 w-3.5" />
                  </button>
                  <span className="num ml-1 text-xs text-muted">{events.length ? activeIndex + 1 : 0} / {events.length}</span>
                </div>
                <span className="mx-1 h-4 w-px bg-line/15" />
                <button className={cx('btn', errorsOnly && 'btn-on')} onClick={() => setErrorsOnly((v) => !v)} title="只看错误（e）">
                  <AlertCircle className="h-3.5 w-3.5" />
                  只看错误
                </button>
                {trace.error_count > 0 && (
                  <button className="btn" onClick={nextError}>下一个错误</button>
                )}
                <button className={cx('btn', hideThinking && 'btn-on')} onClick={() => setHideThinking((v) => !v)}>
                  <Brain className="h-3.5 w-3.5" />
                  隐藏思考
                </button>
                <div className="relative ml-auto">
                  <Search className="pointer-events-none absolute left-2 top-1.5 h-3.5 w-3.5 text-faint" />
                  <input
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="在轨迹里搜索…"
                    className="w-48 rounded-md border border-line/10 bg-panel py-1 pl-7 pr-2 text-xs placeholder:text-faint focus:border-accent/50 focus:outline-none"
                  />
                </div>
                <button className="btn" onClick={() => setClosed(new Set())}>全部展开</button>
                <button className="btn" onClick={() => setClosed(new Set(events.map((e) => e.index)))}>全部折叠</button>
              </div>
            </div>

            <div className="scroll-thin flex-1 overflow-y-auto px-5 py-4">
              {events.length === 0 ? (
                <Empty>没有符合当前筛选的事件。</Empty>
              ) : (
                <div className="mx-auto max-w-4xl space-y-2.5">
                  {events.map((ev, i) => (
                    <div key={ev.index} ref={i === activeIndex ? activeRef : null}>
                      <EventCard
                        event={ev}
                        active={i === activeIndex}
                        open={!closed.has(ev.index)}
                        nested={ev.kind === 'tool_result' && events[i - 1]?.kind === 'tool_call'}
                        onToggle={() => toggle(ev.index)}
                        onSelect={() => setActiveIndex(i)}
                      />
                    </div>
                  ))}
                </div>
              )}
            </div>
          </>
        )}
      </section>
    </div>
  );
}
