import { useEffect, useState } from 'react';
import { DiffEditor } from '@monaco-editor/react';
import {
  ArrowRight,
  Columns2,
  GitCommitHorizontal,
  Info,
  Rows2,
  TrendingDown,
  TrendingUp,
} from 'lucide-react';
import { api } from '../api';
import { configureMonacoTheme } from '../lib/monaco';
import type { EvolutionDetail } from '../types';

interface Props {
  runId: string;
  taskId: string;
  onSelectTask: (taskId: string) => void;
}

export function EvolutionDiffView({ runId, taskId, onSelectTask }: Props) {
  const [evolution, setEvolution] = useState<EvolutionDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [selectedFile, setSelectedFile] = useState<string>('instruction.md');
  const [sideBySide, setSideBySide] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    api
      .getEvolution(runId, taskId)
      .then((data) => {
        if (!cancelled) {
          setEvolution(data);
          const firstChanged =
            data.diffs.find((d) => d.path === 'instruction.md' && d.changed)?.path ??
            data.diffs.find((d) => d.changed)?.path ??
            data.diffs[0]?.path ??
            'instruction.md';
          setSelectedFile(firstChanged);
        }
      })
      .catch(() => {
        if (!cancelled) setEvolution(null);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [runId, taskId]);

  const activeDiff = evolution?.diffs.find((d) => d.path === selectedFile) ?? evolution?.diffs[0];
  const parentMean = evolution?.parent_metrics?.latest_mean ?? evolution?.parent_metrics?.p0_mean;
  const currMean = evolution?.current_metrics.latest_mean ?? evolution?.current_metrics.p0_mean;
  const delta =
    parentMean !== null && parentMean !== undefined && currMean !== null && currMean !== undefined
      ? currMean - parentMean
      : null;

  return (
    <div className="flex h-full min-h-0 flex-col bg-[#0b0c10]">
      {/* Lineage Strip */}
      <div className="shrink-0 border-b border-white/[0.07] bg-[#0e0f14] px-5 py-3">
        <div className="mb-2 flex items-center gap-2 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
          <GitCommitHorizontal className="h-3.5 w-3.5 text-indigo-400" />
          <span>Task Evolution Lineage</span>
        </div>

        {evolution && evolution.lineage.length > 0 ? (
          <div className="flex items-center gap-2 overflow-x-auto pb-0.5">
            {evolution.lineage.map((node, idx) => {
              const active = node.task_id === taskId;
              return (
                <div key={node.task_id} className="flex items-center gap-2 shrink-0">
                  {idx > 0 && <ArrowRight className="h-3.5 w-3.5 text-zinc-600" />}
                  <button
                    onClick={() => onSelectTask(node.task_id)}
                    className={`rounded-lg border px-3 py-2 text-left transition-all ${
                      active
                        ? 'border-indigo-500/60 bg-indigo-500/12 text-zinc-100'
                        : 'border-white/[0.08] bg-[#121319] text-zinc-400 hover:border-white/[0.18] hover:text-zinc-200'
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-[12px] font-medium">{node.task_id}</span>
                      <span className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-zinc-300 tabular-nums">
                        k*={node.k_star}
                      </span>
                    </div>
                    <div className="mt-1 flex items-center gap-2 font-mono text-[11px] text-zinc-500 tabular-nums">
                      <span>p0: {node.p0_mean !== null ? node.p0_mean.toFixed(2) : '—'}</span>
                      <span>·</span>
                      <span>
                        mean: {node.latest_mean !== null ? node.latest_mean.toFixed(3) : '—'}
                      </span>
                    </div>
                  </button>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="text-xs text-zinc-500">Loading lineage...</div>
        )}
      </div>

      {/* Why it changed + Performance Delta */}
      {evolution && (
        <div className="shrink-0 border-b border-white/[0.07] bg-[#101117] px-5 py-3">
          {!evolution.parent_task_id ? (
            <div className="flex items-center gap-2 text-xs text-zinc-400">
              <Info className="h-4 w-4 text-zinc-500" />
              <span>
                <strong className="text-zinc-200">{evolution.task_id}</strong> is a root seed task
                with no parent revision. Select a child node in the lineage above to inspect its
                evolution diff.
              </span>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
              <div className="lg:col-span-2 rounded-lg border border-white/[0.07] bg-[#0c0d12] p-3">
                <div className="flex items-center gap-2 text-[11px] font-medium text-zinc-400">
                  <span className="font-mono text-zinc-200">
                    {evolution.parent_task_id} → {evolution.task_id}
                  </span>
                  {evolution.rationale?.direction && (
                    <span className="rounded bg-indigo-500/15 px-1.5 py-0.5 text-[10px] text-indigo-300 uppercase">
                      {evolution.rationale.direction}
                    </span>
                  )}
                  {evolution.rationale?.proposer_model && (
                    <span className="font-mono text-[10.5px] text-zinc-500">
                      by {evolution.rationale.proposer_model}
                    </span>
                  )}
                </div>
                <p className="mt-1.5 text-[12.5px] leading-relaxed text-zinc-300">
                  {evolution.rationale?.common_failure ||
                    'Evolved from parent task to improve calibration and testability.'}
                </p>
              </div>

              <div className="rounded-lg border border-white/[0.07] bg-[#0c0d12] p-3 flex flex-col justify-between">
                <span className="text-[11px] font-medium text-zinc-500">
                  Solver Performance Impact
                </span>
                <div className="mt-1 flex items-baseline justify-between">
                  <div className="font-mono text-xs text-zinc-400 tabular-nums">
                    {parentMean !== null && parentMean !== undefined ? parentMean.toFixed(3) : '—'}{' '}
                    → {currMean !== null && currMean !== undefined ? currMean.toFixed(3) : '—'}
                  </div>
                  {delta !== null && (
                    <span
                      className={`inline-flex items-center gap-1 font-mono text-sm font-semibold tabular-nums ${
                        delta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {delta >= 0 ? (
                        <TrendingUp className="h-3.5 w-3.5" />
                      ) : (
                        <TrendingDown className="h-3.5 w-3.5" />
                      )}
                      {delta >= 0 ? '+' : ''}
                      {delta.toFixed(3)}
                    </span>
                  )}
                </div>
                <div className="mt-1 font-mono text-[11px] text-zinc-500 tabular-nums">
                  k*: {evolution.parent_metrics?.k_star ?? '—'} →{' '}
                  {evolution.current_metrics.k_star}
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* File Diff Selector + Monaco DiffEditor */}
      {loading ? (
        <div className="flex flex-1 items-center justify-center text-xs text-zinc-500">
          Computing task diff...
        </div>
      ) : evolution && evolution.diffs.length > 0 && activeDiff ? (
        <div className="flex flex-1 min-h-0 flex-col">
          <div className="flex h-10 shrink-0 items-center justify-between border-b border-white/[0.07] bg-[#0d0e12] px-4">
            <div className="flex items-center gap-1.5 overflow-x-auto">
              {evolution.diffs.map((d) => {
                const active = d.path === activeDiff.path;
                return (
                  <button
                    key={d.path}
                    onClick={() => setSelectedFile(d.path)}
                    className={`inline-flex shrink-0 items-center gap-1.5 rounded-md px-2.5 py-1 font-mono text-[11.5px] transition-colors ${
                      active
                        ? 'bg-white/[0.09] text-zinc-100'
                        : 'text-zinc-400 hover:bg-white/[0.04] hover:text-zinc-200'
                    }`}
                  >
                    <span>{d.path}</span>
                    {d.changed && (
                      <span className="h-1.5 w-1.5 rounded-full bg-amber-400" title="Modified" />
                    )}
                  </button>
                );
              })}
            </div>

            <button
              onClick={() => setSideBySide((v) => !v)}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-white/[0.08] bg-white/[0.03] px-2.5 py-1 text-[11.5px] text-zinc-300 hover:bg-white/[0.07]"
            >
              {sideBySide ? (
                <>
                  <Rows2 className="h-3.5 w-3.5 text-zinc-400" />
                  <span>Inline diff</span>
                </>
              ) : (
                <>
                  <Columns2 className="h-3.5 w-3.5 text-zinc-400" />
                  <span>Side by side</span>
                </>
              )}
            </button>
          </div>

          <div className="flex-1 min-h-0">
            <DiffEditor
              height="100%"
              language={activeDiff.language}
              original={activeDiff.original}
              modified={activeDiff.modified}
              theme="rewind-dark"
              keepCurrentOriginalModel
              keepCurrentModifiedModel
              beforeMount={configureMonacoTheme}
              options={{
                readOnly: true,
                renderSideBySide: sideBySide,
                minimap: { enabled: false },
                fontSize: 12.5,
                lineHeight: 20,
                fontFamily: '"JetBrains Mono", ui-monospace, monospace',
                scrollBeyondLastLine: false,
                wordWrap: 'on',
              }}
            />
          </div>
        </div>
      ) : (
        <div className="flex flex-1 items-center justify-center text-xs text-zinc-500">
          No parent-child file diffs available for this task.
        </div>
      )}
    </div>
  );
}
