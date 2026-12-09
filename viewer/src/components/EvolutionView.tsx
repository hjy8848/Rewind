import { useEffect, useState } from 'react';
import { ArrowRight, Columns2, GitCommitHorizontal, Info, Rows2 } from 'lucide-react';
import { api } from '../api';
import type { EvolutionDetail } from '../types';
import { f2, f3, rewardClass } from '../lib/format';
import { DiffView } from './DiffView';
import { Badge, Delta, Empty, Loading, Panel, Segmented, cx } from './ui';

interface Props {
  runId: string;
  taskId: string;
  onSelectTask: (taskId: string) => void;
}

export function EvolutionView({ runId, taskId, onSelectTask }: Props) {
  const [evo, setEvo] = useState<EvolutionDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [file, setFile] = useState('instruction.md');
  const [mode, setMode] = useState<'split' | 'unified'>('unified');

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getEvolution(runId, taskId)
      .then((d) => {
        if (cancelled) return;
        setEvo(d);
        setFile(
          d.diffs.find((x) => x.path === 'instruction.md' && x.changed)?.path ??
            d.diffs.find((x) => x.changed)?.path ??
            d.diffs[0]?.path ??
            'instruction.md'
        );
      })
      .catch((e: Error) => {
        if (!cancelled) {
          setEvo(null);
          setError(e.message);
        }
      })
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [runId, taskId]);

  if (loading && !evo) return <Loading label="计算题目差异…" />;
  if (error) {
    return (
      <Empty>
        <span className="text-bad">读取失败</span>
        <span className="text-xs">{error}</span>
      </Empty>
    );
  }
  if (!evo) return null;

  const active = evo.diffs.find((d) => d.path === file) ?? evo.diffs[0];
  const parent = evo.parent_metrics?.latest_mean ?? evo.parent_metrics?.p0_mean ?? null;
  const now = evo.current_metrics.latest_mean ?? evo.current_metrics.p0_mean ?? null;
  const delta = parent !== null && now !== null ? now - parent : null;
  const changedFiles = evo.diffs.filter((d) => d.changed);
  const maxChange = Math.max(1, ...changedFiles.map((d) => d.added_lines + d.removed_lines));

  return (
    <div className="flex h-full min-h-0 flex-col bg-bg">
      <div className="shrink-0 space-y-3 border-b border-line/10 bg-panel px-5 py-4">
        <div className="flex items-center gap-2">
          <GitCommitHorizontal className="h-4 w-4 text-accent" />
          <span className="eyebrow">演化谱系：这道题是怎么一步步改出来的</span>
        </div>
        <div className="scroll-thin flex items-stretch gap-2 overflow-x-auto pb-1">
          {evo.lineage.map((n, i) => {
            const on = n.task_id === taskId;
            const prev = i > 0 ? evo.lineage[i - 1] : null;
            const pm = prev ? prev.latest_mean ?? prev.p0_mean : null;
            const nm = n.latest_mean ?? n.p0_mean;
            return (
              <div key={n.task_id} className="flex shrink-0 items-center gap-2">
                {i > 0 && (
                  <div className="flex flex-col items-center gap-0.5">
                    <ArrowRight className="h-4 w-4 text-faint" />
                    <Delta value={pm !== null && nm !== null ? nm - pm : null} />
                  </div>
                )}
                <button
                  onClick={() => onSelectTask(n.task_id)}
                  className={cx(
                    'w-56 rounded-lg border px-3 py-2.5 text-left transition-colors',
                    on ? 'border-accent/60 bg-accent/10' : 'border-line/10 bg-panel hover:border-line/30'
                  )}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="num truncate text-[13px] font-semibold">{n.task_id}</span>
                    <Badge className="num">k* {n.k_star}</Badge>
                  </div>
                  <div className="mt-0.5 truncate text-xs text-muted">{n.title}</div>
                  <div className="num mt-1.5 flex gap-3 text-xs text-muted">
                    <span>p0 {f2(n.p0_mean)}</span>
                    <span className={rewardClass(nm)}>当前 {f3(nm)}</span>
                  </div>
                </button>
              </div>
            );
          })}
        </div>
      </div>

      {!evo.parent_task_id ? (
        <div className="m-5 flex items-start gap-3 rounded-xl border border-line/10 bg-panel px-5 py-4 text-sm text-muted">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-faint" />
          <span>
            <b className="num text-fg">{evo.task_id}</b> 是根题，没有父版本。点上面谱系里的子题，查看它相对父题改了什么、为什么改。
          </span>
        </div>
      ) : (
        <>
          <div className="grid shrink-0 grid-cols-1 gap-3 px-5 pt-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)_minmax(0,1fr)]">
            <Panel
              title={
                <span className="flex flex-wrap items-center gap-2">
                  为什么改
                  {evo.rationale?.direction && <Badge tone="accent">{evo.rationale.direction}</Badge>}
                  {evo.rationale?.revision !== undefined && <Badge>第 {evo.rationale.revision} 版</Badge>}
                </span>
              }
              sub={`${evo.parent_task_id} → ${evo.task_id}${evo.rationale?.proposer_model ? ` · 由 ${evo.rationale.proposer_model} 生成` : ''}`}
            >
              <div className="text-xs text-muted">solver 在父题上的共同失败点</div>
              <p className="mt-1 text-sm leading-relaxed">
                {evo.rationale?.common_failure || '没有记录失败点，可能是手工演化或旧版本数据。'}
              </p>
            </Panel>
            <Panel title="solver 表现变化" sub="父题 → 子题（最新平均奖励）">
              <div className="flex items-baseline justify-between">
                <span className="num text-sm text-muted">{f3(parent)} → {f3(now)}</span>
                <span className="text-lg"><Delta value={delta} digits={3} /></span>
              </div>
              {evo.rationale?.parent_pass_rate !== undefined && (
                <div className="num mt-1 text-xs text-faint">出题时父题通过率 {f2(evo.rationale.parent_pass_rate)}</div>
              )}
            </Panel>
            <Panel title="起点变化" sub="k*：父题 → 子题">
              <div className="num text-lg font-semibold">
                {evo.parent_metrics?.k_star ?? '—'} <span className="text-faint">→</span> {evo.current_metrics.k_star}
              </div>
              <div className="mt-1 text-xs text-faint">
                {evo.rationale?.proposer_reward !== undefined ? `proposer 奖励 ${f2(evo.rationale.proposer_reward)}` : '没有 proposer 奖励记录'}
              </div>
            </Panel>
          </div>

          <div className="flex min-h-0 flex-1 flex-col px-5 py-4">
            <div className="panel flex min-h-0 flex-1 flex-col overflow-hidden">
              <div className="flex shrink-0 items-center justify-between gap-3 border-b border-line/10 px-3 py-2">
                <div className="scroll-thin flex items-center gap-1 overflow-x-auto">
                  {evo.diffs.map((d) => {
                    const size = d.added_lines + d.removed_lines;
                    return (
                      <button
                        key={d.path}
                        onClick={() => setFile(d.path)}
                        className={cx(
                          'inline-flex shrink-0 items-center gap-2 rounded-md px-2.5 py-1 text-xs transition-colors',
                          d.path === active?.path ? 'bg-accent/10 text-fg' : 'text-muted hover:bg-line/[0.05] hover:text-fg'
                        )}
                      >
                        <span className="num">{d.path}</span>
                        {d.changed ? (
                          <span className="num flex items-center gap-1">
                            <span className="text-good">+{d.added_lines}</span>
                            <span className="text-bad">−{d.removed_lines}</span>
                            <span className="h-1 w-8 overflow-hidden rounded-full bg-line/10">
                              <span className="block h-full rounded-full bg-accent/70" style={{ width: `${(size / maxChange) * 100}%` }} />
                            </span>
                          </span>
                        ) : (
                          <span className="text-faint">未改</span>
                        )}
                      </button>
                    );
                  })}
                </div>
                <Segmented
                  value={mode}
                  onChange={setMode}
                  options={[
                    { value: 'unified', label: <span className="inline-flex items-center gap-1"><Rows2 className="h-3.5 w-3.5" />合并</span> },
                    { value: 'split', label: <span className="inline-flex items-center gap-1"><Columns2 className="h-3.5 w-3.5" />并排</span> },
                  ]}
                />
              </div>
              <div className="min-h-0 flex-1">
                {active ? (
                  <DiffView
                    original={active.original}
                    modified={active.modified}
                    mode={mode}
                    originalLabel={evo.parent_task_id ?? ''}
                    modifiedLabel={evo.task_id}
                  />
                ) : (
                  <Empty>没有可比较的文件。</Empty>
                )}
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
