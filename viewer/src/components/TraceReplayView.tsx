import { memo, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  Brain,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Copy,
  Pause,
  Play,
  Search,
  Sparkles,
  Terminal,
  User,
  Wrench,
} from 'lucide-react';
import { api } from '../api';
import type { TaskDetail, TraceDetail, TraceEvent } from '../types';

interface Props {
  runId: string;
  task: TaskDetail;
  selectedTraceId: string | null;
  onSelectTrace: (traceId: string) => void;
}

function rewardColor(reward: number | null): string {
  if (reward === null) return 'text-zinc-400 bg-zinc-500/10 border-zinc-500/20';
  if (reward >= 0.999) return 'text-emerald-300 bg-emerald-500/10 border-emerald-500/30';
  if (reward >= 0.25) return 'text-amber-300 bg-amber-500/10 border-amber-500/30';
  return 'text-rose-300 bg-rose-500/10 border-rose-500/30';
}

const EventCard = memo(function EventCard({
  event,
  isActive,
  isExpanded,
  onToggle,
  onSelect,
}: {
  event: TraceEvent;
  isActive: boolean;
  isExpanded: boolean;
  onToggle: () => void;
  onSelect: () => void;
}) {
  const [copied, setCopied] = useState(false);
  const [showAllLines, setShowAllLines] = useState(false);

  const lines = useMemo(() => (event.content || '').split('\n'), [event.content]);
  const isLong = lines.length > 18 && !showAllLines;
  const displayedContent = isLong ? lines.slice(0, 18).join('\n') : event.content;

  const icon = (() => {
    switch (event.kind) {
      case 'thinking':
        return <Brain className="h-3.5 w-3.5 text-indigo-400" />;
      case 'tool_call':
        return <Wrench className="h-3.5 w-3.5 text-sky-400" />;
      case 'tool_result':
        return event.is_error ? (
          <AlertCircle className="h-3.5 w-3.5 text-rose-400" />
        ) : (
          <Terminal className="h-3.5 w-3.5 text-emerald-400" />
        );
      case 'verifier':
        return event.is_error ? (
          <AlertCircle className="h-3.5 w-3.5 text-rose-400" />
        ) : (
          <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
        );
      case 'user':
        return <User className="h-3.5 w-3.5 text-zinc-400" />;
      default:
        return <Sparkles className="h-3.5 w-3.5 text-violet-400" />;
    }
  })();

  const handleCopy = async (e: React.MouseEvent) => {
    e.stopPropagation();
    await navigator.clipboard.writeText(event.content || '');
    setCopied(true);
    setTimeout(() => setCopied(false), 1400);
  };

  return (
    <div
      onClick={onSelect}
      className={`rounded-lg border transition-all ${
        isActive
          ? 'border-indigo-500/60 bg-[#14161f] ring-1 ring-indigo-500/20'
          : event.is_error
            ? 'border-rose-500/30 bg-[#151115] hover:border-rose-500/50'
            : 'border-white/[0.07] bg-[#101116] hover:border-white/[0.14]'
      }`}
    >
      {/* Header */}
      <div
        onClick={(e) => {
          e.stopPropagation();
          onSelect();
          onToggle();
        }}
        className="flex cursor-pointer items-center justify-between gap-3 px-3.5 py-2.5"
      >
        <div className="flex items-center gap-2.5 min-w-0">
          <span className="font-mono text-[10.5px] text-zinc-500 tabular-nums w-6 shrink-0">
            #{event.index}
          </span>
          {icon}
          <span className="truncate text-[12.5px] font-medium text-zinc-200">{event.title}</span>
          {event.is_error && (
            <span className="shrink-0 rounded bg-rose-500/15 px-1.5 py-0.5 text-[10px] font-medium text-rose-300">
              ERROR
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {event.content && (
            <button
              onClick={handleCopy}
              title="Copy content"
              className="rounded p-1 text-zinc-500 hover:bg-white/[0.06] hover:text-zinc-200 transition-colors"
            >
              {copied ? (
                <Check className="h-3.5 w-3.5 text-emerald-400" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
            </button>
          )}
          <ChevronDown
            className={`h-3.5 w-3.5 text-zinc-500 transition-transform ${
              isExpanded ? 'rotate-0' : '-rotate-90'
            }`}
          />
        </div>
      </div>

      {/* Body */}
      {isExpanded && (
        <div className="border-t border-white/[0.06] px-3.5 py-3">
          {event.kind === 'thinking' ? (
            <div className="rounded-md border-l-2 border-indigo-500/40 bg-indigo-500/[0.04] px-3 py-2 text-[12.5px] leading-relaxed text-zinc-300 whitespace-pre-wrap">
              {displayedContent}
            </div>
          ) : event.kind === 'tool_call' ? (
            <div className="space-y-2">
              {event.command && (
                <pre className="overflow-x-auto rounded-md border border-white/[0.07] bg-[#090a0e] p-3 font-mono text-[12px] leading-relaxed text-sky-200">
                  <span className="select-none text-zinc-600">$ </span>
                  {event.command}
                </pre>
              )}
              {event.arguments !== undefined &&
                !(
                  typeof event.arguments === 'object' &&
                  event.arguments !== null &&
                  Object.keys(event.arguments as Record<string, unknown>).length === 1 &&
                  'command' in (event.arguments as Record<string, unknown>)
                ) && (
                  <pre className="overflow-x-auto rounded-md border border-white/[0.06] bg-[#090a0e] p-3 font-mono text-[11.5px] text-zinc-300">
                    {JSON.stringify(event.arguments, null, 2)}
                  </pre>
                )}
            </div>
          ) : event.kind === 'tool_result' || event.kind === 'verifier' ? (
            <pre
              className={`overflow-x-auto rounded-md border p-3 font-mono text-[11.5px] leading-relaxed whitespace-pre-wrap ${
                event.is_error
                  ? 'border-rose-500/25 bg-[#120b0e] text-rose-200/90'
                  : 'border-white/[0.06] bg-[#090a0e] text-zinc-300'
              }`}
            >
              {displayedContent || '(empty output)'}
            </pre>
          ) : (
            <div className="text-[13px] leading-relaxed text-zinc-200 whitespace-pre-wrap">
              {displayedContent}
            </div>
          )}

          {lines.length > 18 && (
            <button
              onClick={(e) => {
                e.stopPropagation();
                setShowAllLines((v) => !v);
              }}
              className="mt-2 text-[11.5px] font-medium text-indigo-400 hover:text-indigo-300"
            >
              {showAllLines ? 'Collapse output' : `Show all ${lines.length} lines`}
            </button>
          )}
        </div>
      )}
    </div>
  );
});

export function TraceReplayView({ runId, task, selectedTraceId, onSelectTrace }: Props) {
  const [trace, setTrace] = useState<TraceDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorsOnly, setErrorsOnly] = useState(false);
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [collapsedSet, setCollapsedSet] = useState<Set<number>>(new Set());
  const activeCardRef = useRef<HTMLDivElement | null>(null);

  const effectiveTraceId = selectedTraceId ?? task.traces[0]?.trace_id ?? null;

  useEffect(() => {
    if (!effectiveTraceId) {
      setTrace(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setPlaying(false);
    api
      .getTrace(runId, effectiveTraceId)
      .then((data) => {
        if (!cancelled) {
          setTrace(data);
          setActiveIndex(0);
          setCollapsedSet(new Set());
        }
      })
      .catch(() => {
        if (!cancelled) setTrace(null);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [runId, effectiveTraceId]);

  const filteredEvents = useMemo(() => {
    if (!trace) return [];
    const q = query.trim().toLowerCase();
    return trace.events.filter((ev) => {
      if (errorsOnly && !ev.is_error) return false;
      if (!q) return true;
      return (
        ev.title.toLowerCase().includes(q) ||
        (ev.content || '').toLowerCase().includes(q) ||
        (ev.tool_name || '').toLowerCase().includes(q)
      );
    });
  }, [trace, errorsOnly, query]);

  useEffect(() => {
    if (activeIndex >= filteredEvents.length && filteredEvents.length > 0) {
      setActiveIndex(filteredEvents.length - 1);
    }
  }, [filteredEvents.length, activeIndex]);

  useEffect(() => {
    if (!playing || filteredEvents.length === 0) return;
    const timer = window.setInterval(() => {
      setActiveIndex((prev) => {
        if (prev >= filteredEvents.length - 1) {
          setPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 1200);
    return () => window.clearInterval(timer);
  }, [playing, filteredEvents.length]);

  useEffect(() => {
    activeCardRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, [activeIndex]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      if (e.key === 'ArrowRight' || e.key === ']') {
        e.preventDefault();
        setActiveIndex((i) => Math.min(filteredEvents.length - 1, i + 1));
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
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [filteredEvents.length]);

  const toggleCollapse = (idx: number) => {
    setCollapsedSet((prev) => {
      const next = new Set(prev);
      if (next.has(idx)) next.delete(idx);
      else next.add(idx);
      return next;
    });
  };

  const collapseAll = () => {
    setCollapsedSet(new Set(filteredEvents.map((e) => e.index)));
  };

  const expandAll = () => {
    setCollapsedSet(new Set());
  };

  const jumpToNextError = () => {
    const nextIdx = filteredEvents.findIndex((e, idx) => idx > activeIndex && e.is_error);
    if (nextIdx !== -1) {
      setActiveIndex(nextIdx);
      return;
    }
    const firstIdx = filteredEvents.findIndex((e) => e.is_error);
    if (firstIdx !== -1) setActiveIndex(firstIdx);
  };

  return (
    <div className="flex h-full min-h-0 flex-col bg-[#0b0c10]">
      {/* Rollout Switcher Strip */}
      <div className="flex items-center gap-1.5 overflow-x-auto border-b border-white/[0.07] bg-[#0e0f14] px-4 py-2">
        {task.traces.length === 0 ? (
          <span className="text-xs text-zinc-500">No recorded trajectories for this task yet.</span>
        ) : (
          task.traces.map((tr) => {
            const active = tr.trace_id === effectiveTraceId;
            return (
              <button
                key={tr.trace_id}
                onClick={() => onSelectTrace(tr.trace_id)}
                className={`inline-flex shrink-0 items-center gap-2 rounded-md border px-2.5 py-1 text-[12px] transition-colors ${
                  active
                    ? 'border-indigo-500/50 bg-indigo-500/15 text-zinc-100'
                    : 'border-white/[0.07] bg-white/[0.02] text-zinc-400 hover:bg-white/[0.06] hover:text-zinc-200'
                }`}
              >
                <span
                  className={`rounded px-1 py-0.2 text-[10px] font-medium uppercase ${
                    tr.role === 'proposer'
                      ? 'bg-violet-500/20 text-violet-300'
                      : 'bg-sky-500/15 text-sky-300'
                  }`}
                >
                  {tr.role}
                </span>
                <span>{tr.label.replace(/^Proposer\s*·\s*/i, '')}</span>
                {tr.reward !== null && (
                  <span className="font-mono text-[11px] font-semibold tabular-nums text-zinc-200">
                    {tr.reward.toFixed(3)}
                  </span>
                )}
              </button>
            );
          })
        )}
      </div>

      {/* Trace Header + Playback Controls */}
      {trace && (
        <div className="shrink-0 border-b border-white/[0.07] bg-[#101117] px-5 py-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                    {trace.role === 'proposer' ? 'Proposer trace' : 'Solver trace'}
                  </span>
                  <span className="text-zinc-700">·</span>
                  <span className="text-[13px] font-semibold text-zinc-100">{trace.label}</span>
                  <span className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10.5px] text-zinc-400">
                    {trace.model}
                  </span>
                </div>
                <div className="mt-0.5 flex items-center gap-2 font-mono text-[11.5px] text-zinc-500 tabular-nums">
                  <span>{trace.event_count} events</span>
                  {trace.duration_s !== null && (
                    <>
                      <span>·</span>
                      <span>{trace.duration_s.toFixed(1)}s</span>
                    </>
                  )}
                  {trace.tests_total > 0 && (
                    <>
                      <span>·</span>
                      <span>
                        {trace.tests_passed}/{trace.tests_total} tests
                      </span>
                    </>
                  )}
                  {trace.error_count > 0 && (
                    <>
                      <span>·</span>
                      <span className="text-rose-400">{trace.error_count} errors</span>
                    </>
                  )}
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2">
              {trace.reward !== null && (
                <div
                  className={`rounded-md border px-2.5 py-1 font-mono text-sm font-semibold tabular-nums ${rewardColor(
                    trace.reward
                  )}`}
                >
                  {trace.reward.toFixed(3)}
                </div>
              )}

              <button
                onClick={() => setErrorsOnly((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[12px] transition-colors ${
                  errorsOnly
                    ? 'border-rose-500/40 bg-rose-500/15 text-rose-200'
                    : 'border-white/[0.08] bg-white/[0.03] text-zinc-300 hover:bg-white/[0.07]'
                }`}
              >
                <AlertCircle className="h-3.5 w-3.5" />
                <span>仅看错误</span>
              </button>

              {trace.error_count > 0 && (
                <button
                  onClick={jumpToNextError}
                  className="rounded-md border border-white/[0.08] bg-white/[0.03] px-2.5 py-1 text-[12px] text-zinc-300 hover:bg-white/[0.07]"
                >
                  定位错误
                </button>
              )}

              <div className="relative w-44">
                <Search className="pointer-events-none absolute left-2.5 top-1.5 h-3.5 w-3.5 text-zinc-500" />
                <input
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Search trace..."
                  className="w-full rounded-md border border-white/[0.08] bg-[#09090b] py-1 pl-8 pr-2.5 text-[12px] text-zinc-200 placeholder:text-zinc-600 focus:border-indigo-500/50 focus:outline-none"
                />
              </div>

              <button
                onClick={expandAll}
                className="rounded-md border border-white/[0.08] px-2 py-1 text-[11px] text-zinc-400 hover:bg-white/[0.06] hover:text-zinc-200"
              >
                展开
              </button>
              <button
                onClick={collapseAll}
                className="rounded-md border border-white/[0.08] px-2 py-1 text-[11px] text-zinc-400 hover:bg-white/[0.06] hover:text-zinc-200"
              >
                折叠
              </button>
            </div>
          </div>

          {/* Documentary Step Playback Bar */}
          {filteredEvents.length > 0 && (
            <div className="mt-3 flex items-center gap-3">
              <div className="flex items-center gap-1">
                <button
                  onClick={() => setActiveIndex((i) => Math.max(0, i - 1))}
                  disabled={activeIndex === 0}
                  className="rounded border border-white/[0.08] bg-white/[0.03] p-1 text-zinc-300 hover:bg-white/[0.08] disabled:opacity-30"
                  title="Previous step (←)"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                </button>
                <button
                  onClick={() => setPlaying((p) => !p)}
                  className="inline-flex items-center gap-1 rounded border border-indigo-500/40 bg-indigo-500/15 px-2.5 py-1 text-[11.5px] font-medium text-indigo-200 hover:bg-indigo-500/25"
                  title="Play / Pause (Space)"
                >
                  {playing ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                  <span>{playing ? 'Pause' : 'Play'}</span>
                </button>
                <button
                  onClick={() =>
                    setActiveIndex((i) => Math.min(filteredEvents.length - 1, i + 1))
                  }
                  disabled={activeIndex >= filteredEvents.length - 1}
                  className="rounded border border-white/[0.08] bg-white/[0.03] p-1 text-zinc-300 hover:bg-white/[0.08] disabled:opacity-30"
                  title="Next step (→)"
                >
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>

              <span className="font-mono text-[11.5px] text-zinc-400 tabular-nums shrink-0">
                Step {activeIndex + 1} / {filteredEvents.length}
              </span>

              <div className="flex flex-1 items-center gap-1">
                {filteredEvents.map((ev, idx) => (
                  <button
                    key={ev.index}
                    onClick={() => setActiveIndex(idx)}
                    title={`#${ev.index} ${ev.title}`}
                    className={`h-1.5 flex-1 rounded-full transition-colors ${
                      idx === activeIndex
                        ? 'bg-indigo-400'
                        : ev.is_error
                          ? 'bg-rose-500/70'
                          : idx < activeIndex
                            ? 'bg-zinc-500'
                            : 'bg-white/[0.08]'
                    }`}
                  />
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Timeline Events */}
      <div className="flex-1 overflow-y-auto px-5 py-4">
        {loading ? (
          <div className="py-12 text-center text-xs text-zinc-500">Loading trajectory...</div>
        ) : !trace ? (
          <div className="py-12 text-center text-xs text-zinc-500">
            Select a rollout to replay its execution timeline.
          </div>
        ) : filteredEvents.length === 0 ? (
          <div className="py-12 text-center text-xs text-zinc-500">
            No events match the current filter.
          </div>
        ) : (
          <div className="mx-auto max-w-4xl space-y-2.5">
            {filteredEvents.map((ev, idx) => (
              <div key={ev.index} ref={idx === activeIndex ? activeCardRef : null}>
                <EventCard
                  event={ev}
                  isActive={idx === activeIndex}
                  isExpanded={!collapsedSet.has(ev.index)}
                  onToggle={() => toggleCollapse(ev.index)}
                  onSelect={() => setActiveIndex(idx)}
                />
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
