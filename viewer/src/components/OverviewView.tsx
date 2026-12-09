import { useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, ArrowUpDown, CornerDownRight, Download, Search } from 'lucide-react';
import type { RunMetrics, RunOverview, RunSummary, TaskSummary } from '../types';
import { BAND_HI, BAND_LO, downloadText, f2, f3, mean, pct, scoreOf, toCsv, zoneOf } from '../lib/format';
import { axisStyle, exportChartPng, tooltipStyle, useChart } from '../lib/charts';
import { Badge, Delta, Empty, ExportButton, Panel, Stat, ZoneBadge, ZoneLegend, cx } from './ui';

interface Props {
  run: RunSummary | undefined;
  overview: RunOverview;
  metrics: RunMetrics | null;
  theme: string;
  onOpenTask: (taskId: string) => void;
}

export function OverviewView({ run, overview, metrics, theme, onOpenTask }: Props) {
  const tasks = overview.tasks;
  const p0Mean = mean(tasks.map((t) => t.p0_mean));
  const nowMean = mean(tasks.map(scoreOf));
  const rewound = tasks.filter((t) => t.initial_k_star > 0).length;
  const curve = metrics?.curve ?? [];
  const validAll = curve.reduce((s, c) => s + c.valid_groups, 0);
  const groupsAll = curve.reduce((s, c) => s + c.groups, 0);
  const evolvedDelta = mean((metrics?.evolved ?? []).map((e) => (e.mean !== null && e.parent_mean !== null ? e.mean - e.parent_mean : null)));
  const judged = (metrics?.admitted ?? 0) + (metrics?.rejected ?? 0);

  return (
    <div className="scroll-thin h-full overflow-y-auto">
      <div className="mx-auto max-w-[1400px] space-y-4 p-5">
        <div className="rise flex flex-wrap items-center gap-x-4 gap-y-1">
          <h1 className="text-lg font-semibold">{run?.condition ?? overview.run_id}</h1>
          <span className="num text-xs text-muted">{overview.run_id}</span>
          {run?.backend && <Badge>{run.backend}</Badge>}
          {run?.git_commit && <Badge className="num">{run.git_commit}</Badge>}
        </div>

        <div className="rise grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-8">
          <Stat label="题目" value={tasks.length} sub={`${rewound} 道需要回退起跑`} />
          <Stat
            label="准入"
            value={judged ? `${metrics!.admitted}/${judged}` : '—'}
            tone={judged && metrics!.rejected === 0 ? 'good' : undefined}
            sub={judged ? `${metrics!.rejected} 道被拒绝` : '无校准判定记录'}
          />
          <Stat label="p0 均值" value={f2(p0Mean)} sub="不给前缀的平均奖励" hint="所有题目 k=0 时的 solver 平均奖励" />
          <Stat
            label="当前均值"
            value={f2(nowMean)}
            tone="accent"
            sub={p0Mean !== null && nowMean !== null ? <Delta value={nowMean - p0Mean} /> : undefined}
            hint="每题最新训练奖励，没有训练记录时取校准时的值"
          />
          <Stat
            label="有效组占比"
            value={groupsAll ? pct(validAll / groupsAll) : '—'}
            tone={groupsAll && validAll / groupsAll >= 0.5 ? 'good' : 'warn'}
            sub={groupsAll ? `${validAll} / ${groupsAll} 组有梯度` : '还没有训练数据'}
            hint="组内奖励方差大于 0 的 rollout 组占比，越高说明可学信号越多"
          />
          <Stat
            label="演化题增益"
            value={evolvedDelta === null ? '—' : <Delta value={evolvedDelta} />}
            sub={`${metrics?.evolved.length ?? 0} 道由瓶颈生成`}
            hint="子题相对父题的平均奖励变化"
          />
          <Stat label="GPU 小时" value={overview.budget.total_gpu_hours.toFixed(2)} sub={`${overview.budget.total_rollouts} 次 rollout`} />
          <Stat label="API 花费" value={`$${overview.budget.total_api_cost_usd.toFixed(2)}`} />
        </div>

        <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
          <Landscape tasks={tasks} theme={theme} onOpenTask={onOpenTask} />
          <div className="grid gap-4">
            <KStarPanel metrics={metrics} theme={theme} />
            <RejectPanel metrics={metrics} />
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
          <SignalCurve metrics={metrics} theme={theme} />
          <BudgetPanel overview={overview} />
        </div>

        <TaskTable tasks={tasks} onOpenTask={onOpenTask} runId={overview.run_id} />
      </div>
    </div>
  );
}

function Landscape({ tasks, theme, onOpenTask }: { tasks: TaskSummary[]; theme: string; onOpenTask: (id: string) => void }) {
  const plotted = tasks.filter((t) => t.p0_mean !== null && scoreOf(t) !== null);
  const { ref, handle } = useChart(
    (t) => {
      if (!plotted.length) return null;
      const color = (k: number) => (k === 0 ? t.faint : t.accent);
      return {
        grid: { top: 16, right: 24, bottom: 44, left: 52 },
        tooltip: {
          ...tooltipStyle(t),
          formatter: (p: { data?: { task?: TaskSummary } }) => {
            const task = p.data?.task;
            if (!task) return '';
            return `<div style="font-size:12px"><b style="font-family:JetBrains Mono,monospace">${task.task_id}</b><br/>
              ${task.title}<br/>
              <span style="font-family:JetBrains Mono,monospace">k* ${task.initial_k_star} → ${task.k_star} · p0 ${f2(task.p0_mean)} → ${f2(scoreOf(task))}</span><br/>
              <span style="color:${t.muted}">点击进入校准页</span></div>`;
          },
        },
        xAxis: { type: 'value', name: 'p0：不给前缀时的平均奖励', nameLocation: 'middle', nameGap: 28, min: 0, max: 1, ...axisStyle(t), splitLine: { show: false } },
        yAxis: { type: 'value', name: '当前平均奖励', min: 0, max: 1, ...axisStyle(t) },
        series: [
          {
            type: 'line',
            silent: true,
            symbol: 'none',
            data: [[0, 0], [1, 1]],
            lineStyle: { color: t.faint, type: 'dashed', width: 1 },
            markArea: {
              silent: true,
              itemStyle: { color: t.good, opacity: 0.08 },
              label: { show: true, position: 'insideTopLeft', color: t.good, fontSize: 11, formatter: '可学区间' },
              data: [[{ yAxis: BAND_LO }, { yAxis: BAND_HI }]],
            },
          },
          {
            type: 'scatter',
            data: plotted.map((task) => ({
              value: [task.p0_mean, scoreOf(task)],
              task,
              symbol: task.parent_task_id ? 'diamond' : 'circle',
              symbolSize: Math.min(26, 11 + task.solver_trace_count * 1.2),
              itemStyle: {
                color: color(task.k_star),
                opacity: 0.8,
                borderColor: t.panel,
                borderWidth: 1.5,
              },
            })),
            emphasis: { scale: 1.25 },
          },
        ],
      };
    },
    [plotted],
    theme,
    (p) => {
      const task = (p.data as { task?: TaskSummary } | undefined)?.task;
      if (task) onOpenTask(task.task_id);
    }
  );

  return (
    <Panel
      title="题目全景：回退起跑是否让题目变得可学？"
      sub="横轴是不给前缀时的奖励，纵轴是当前奖励。虚线以上表示比最初更好；落在绿带里表示现在可学。菱形是演化出来的题，实心靛色表示 k* 大于 0。"
      actions={plotted.length ? <ExportButton onClick={() => exportChartPng(handle.current, 'task-landscape.png')} /> : null}
    >
      {plotted.length ? <div ref={ref} className="h-[360px] w-full" /> : <Empty>没有同时具备 p0 和当前奖励的题目。</Empty>}
    </Panel>
  );
}

function KStarPanel({ metrics, theme }: { metrics: RunMetrics | null; theme: string }) {
  const rows = metrics?.k_star_counts ?? [];
  const { ref, handle } = useChart(
    (t) => {
      if (!rows.length) return null;
      return {
        grid: { top: 30, right: 12, bottom: 30, left: 36 },
        legend: { top: 0, right: 0, textStyle: { color: t.muted, fontSize: 11 }, itemWidth: 10, itemHeight: 10 },
        tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, ...tooltipStyle(t) },
        xAxis: { type: 'category', data: rows.map((r) => `k*=${r.k}`), ...axisStyle(t), splitLine: { show: false } },
        yAxis: { type: 'value', minInterval: 1, ...axisStyle(t) },
        series: [
          { name: '校准时', type: 'bar', data: rows.map((r) => r.initial), itemStyle: { color: t.faint, borderRadius: [3, 3, 0, 0] }, barMaxWidth: 22 },
          { name: '现在', type: 'bar', data: rows.map((r) => r.current), itemStyle: { color: t.accent, borderRadius: [3, 3, 0, 0] }, barMaxWidth: 22 },
        ],
      };
    },
    [rows],
    theme
  );
  return (
    <Panel
      title="k* 分布"
      sub="校准时 vs 现在。右移的柱子说明训练把题目往更靠前的起点推。"
      actions={rows.length ? <ExportButton onClick={() => exportChartPng(handle.current, 'k-star-distribution.png')} /> : null}
    >
      {rows.length ? <div ref={ref} className="h-[170px] w-full" /> : <Empty>没有 k* 数据。</Empty>}
    </Panel>
  );
}

function RejectPanel({ metrics }: { metrics: RunMetrics | null }) {
  const reasons = metrics?.reject_reasons ?? [];
  const max = Math.max(1, ...reasons.map((r) => r.count));
  return (
    <Panel title="被拒绝的原因" sub="为什么有些题进不了训练池">
      {reasons.length ? (
        <ul className="space-y-2">
          {reasons.map((r) => (
            <li key={r.reason}>
              <div className="flex items-baseline justify-between gap-3 text-sm">
                <span className="min-w-0 truncate" title={r.reason}>{r.reason}</span>
                <span className="num shrink-0 font-semibold">{r.count}</span>
              </div>
              <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-line/10">
                <div className="h-full rounded-full bg-bad/70" style={{ width: `${(r.count / max) * 100}%` }} />
              </div>
            </li>
          ))}
        </ul>
      ) : (
        <Empty className="py-6">没有被拒绝的题目。</Empty>
      )}
    </Panel>
  );
}

function SignalCurve({ metrics, theme }: { metrics: RunMetrics | null; theme: string }) {
  const curve = metrics?.curve ?? [];
  const { ref, handle } = useChart(
    (t) => {
      if (!curve.length) return null;
      const kMax = Math.max(1, ...curve.map((c) => c.mean_k_star));
      return {
        grid: { top: 34, right: 52, bottom: 36, left: 48 },
        legend: { top: 0, left: 0, textStyle: { color: t.muted, fontSize: 11 }, itemWidth: 14, itemHeight: 8 },
        tooltip: { trigger: 'axis', ...tooltipStyle(t) },
        xAxis: { type: 'category', name: '训练步', nameLocation: 'middle', nameGap: 24, data: curve.map((c) => c.step), ...axisStyle(t), splitLine: { show: false } },
        yAxis: [
          { type: 'value', min: 0, max: 1, ...axisStyle(t) },
          { type: 'value', min: 0, max: Math.ceil(kMax), name: '平均 k*', ...axisStyle(t), splitLine: { show: false } },
        ],
        series: [
          {
            name: '有效组占比',
            type: 'line',
            smooth: 0.2,
            symbol: 'none',
            data: curve.map((c) => c.valid_fraction),
            lineStyle: { color: t.good, width: 2.5 },
            areaStyle: { color: t.good, opacity: 0.1 },
          },
          {
            name: '平均奖励',
            type: 'line',
            smooth: 0.2,
            symbol: 'none',
            data: curve.map((c) => c.mean_reward),
            lineStyle: { color: t.fg, width: 2 },
            markArea: { silent: true, itemStyle: { color: t.good, opacity: 0.06 }, data: [[{ yAxis: BAND_LO }, { yAxis: BAND_HI }]] },
          },
          {
            name: '平均 k*（右轴）',
            type: 'line',
            yAxisIndex: 1,
            step: 'end',
            symbol: 'none',
            data: curve.map((c) => c.mean_k_star),
            lineStyle: { color: t.accent, width: 2, type: 'dashed' },
          },
        ],
      };
    },
    [curve],
    theme
  );
  return (
    <Panel
      title="可学信号：训练过程中有多少 rollout 组真的带梯度？"
      sub="有效组 = 组内奖励方差大于 0。REWIND 的目标是让这条线比 B1 更高、更稳。"
      actions={curve.length ? <ExportButton onClick={() => exportChartPng(handle.current, 'learnable-signal.png')} /> : null}
    >
      {curve.length ? <div ref={ref} className="h-[260px] w-full" /> : <Empty>还没有训练期数据（rollout_groups.jsonl 为空）。</Empty>}
    </Panel>
  );
}

function BudgetPanel({ overview }: { overview: RunOverview }) {
  const rows = overview.budget.by_phase;
  const maxGpu = Math.max(1e-9, ...rows.map((r) => r.gpu_hours));
  return (
    <Panel title="预算去向" sub="所有条件共用同一本账，按阶段拆开">
      {rows.length ? (
        <ul className="space-y-3">
          {rows.map((r) => (
            <li key={r.phase}>
              <div className="flex items-baseline justify-between text-sm">
                <span className="font-medium">{r.phase}</span>
                <span className="num text-muted">{r.gpu_hours.toFixed(2)} h</span>
              </div>
              <div className="mt-1 h-2 overflow-hidden rounded-full bg-line/10">
                <div className="h-full rounded-full bg-accent/70" style={{ width: `${(r.gpu_hours / maxGpu) * 100}%` }} />
              </div>
              <div className="num mt-1 flex gap-3 text-xs text-faint">
                <span>{r.rollouts} rollouts</span>
                <span>${r.api_cost_usd.toFixed(2)}</span>
                <span>{(r.tokens / 1000).toFixed(0)}k tokens</span>
              </div>
            </li>
          ))}
        </ul>
      ) : (
        <Empty>预算账本为空。</Empty>
      )}
    </Panel>
  );
}

type SortKey = 'task_id' | 'k_star' | 'p0' | 'now' | 'delta' | 'traces' | 'errors';

function TaskTable({ tasks, onOpenTask, runId }: { tasks: TaskSummary[]; onOpenTask: (id: string) => void; runId: string }) {
  const [query, setQuery] = useState('');
  const [sort, setSort] = useState<{ key: SortKey; dir: 1 | -1 }>({ key: 'delta', dir: -1 });

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const value = (t: TaskSummary): number | string | null => {
      switch (sort.key) {
        case 'task_id': return t.task_id;
        case 'k_star': return t.k_star;
        case 'p0': return t.p0_mean;
        case 'now': return scoreOf(t);
        case 'delta': return t.p0_mean !== null && scoreOf(t) !== null ? scoreOf(t)! - t.p0_mean : null;
        case 'traces': return t.solver_trace_count;
        case 'errors': return t.error_count;
      }
    };
    return tasks
      .filter((t) => !q || `${t.task_id} ${t.title} ${t.task_category}`.toLowerCase().includes(q))
      .sort((a, b) => {
        const va = value(a);
        const vb = value(b);
        if (va === null && vb === null) return 0;
        if (va === null) return 1;
        if (vb === null) return -1;
        return (va < vb ? -1 : va > vb ? 1 : 0) * sort.dir;
      });
  }, [tasks, query, sort]);

  const head = (key: SortKey, label: string, align: 'left' | 'right' = 'right') => {
    const on = sort.key === key;
    const Icon = !on ? ArrowUpDown : sort.dir === 1 ? ArrowUp : ArrowDown;
    return (
      <th className={cx('px-3 py-2 font-medium', align === 'right' ? 'text-right' : 'text-left')}>
        <button
          onClick={() => setSort({ key, dir: on ? (sort.dir === 1 ? -1 : 1) : -1 })}
          className={cx('inline-flex items-center gap-1 hover:text-fg', on && 'text-fg')}
        >
          {label}
          <Icon className="h-3 w-3" />
        </button>
      </th>
    );
  };

  const exportCsv = () =>
    downloadText(
      `${runId}-tasks.csv`,
      toCsv([
        ['task_id', 'title', 'category', 'n_steps', 'initial_k_star', 'k_star', 'p0_mean', 'latest_mean', 'parent', 'solver_traces', 'errors'],
        ...rows.map((t) => [t.task_id, t.title, t.task_category, t.n_steps, t.initial_k_star, t.k_star, t.p0_mean, t.latest_mean, t.parent_task_id, t.solver_trace_count, t.error_count]),
      ])
    );

  return (
    <Panel
      title={`全部题目（${rows.length}）`}
      sub="点任意一行进入这道题的校准页。默认按“当前相对 p0 的提升”排序。"
      actions={
        <>
          <div className="relative">
            <Search className="pointer-events-none absolute left-2 top-1.5 h-3.5 w-3.5 text-faint" />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="筛选题目…"
              className="w-44 rounded-md border border-line/10 bg-panel py-1 pl-7 pr-2 text-xs placeholder:text-faint focus:border-accent/50 focus:outline-none"
            />
          </div>
          <button onClick={exportCsv} className="btn" title="导出当前表格为 CSV">
            <Download className="h-3.5 w-3.5" />
            CSV
          </button>
        </>
      }
      bodyClassName="px-0 pb-0"
    >
      <div className="overflow-x-auto">
        <table className="w-full min-w-[860px] text-sm">
          <thead className="border-y border-line/10 bg-raised/60 text-xs text-muted">
            <tr>
              {head('task_id', '题目', 'left')}
              <th className="px-3 py-2 text-right font-medium">步数</th>
              {head('k_star', 'k*')}
              {head('p0', 'p0')}
              {head('now', '当前')}
              {head('delta', '提升')}
              <th className="px-3 py-2 text-left font-medium">状态</th>
              {head('traces', '轨迹')}
              {head('errors', '错误')}
            </tr>
          </thead>
          <tbody>
            {rows.map((t) => {
              const now = scoreOf(t);
              return (
                <tr
                  key={t.task_id}
                  onClick={() => onOpenTask(t.task_id)}
                  className="cursor-pointer border-b border-line/[0.06] transition-colors hover:bg-accent/[0.05]"
                >
                  <td className="max-w-[360px] px-3 py-2.5">
                    <div className="flex items-center gap-1.5">
                      {t.parent_task_id && <CornerDownRight className="h-3.5 w-3.5 shrink-0 text-violet" />}
                      <span className="num truncate font-medium">{t.task_id}</span>
                    </div>
                    <div className="truncate text-xs text-muted">{t.title}</div>
                  </td>
                  <td className="num px-3 py-2.5 text-right text-muted">{t.n_steps || '—'}</td>
                  <td className="num px-3 py-2.5 text-right">
                    {t.initial_k_star !== t.k_star ? (
                      <span><span className="text-faint">{t.initial_k_star}→</span><b>{t.k_star}</b></span>
                    ) : (
                      <b>{t.k_star}</b>
                    )}
                  </td>
                  <td className="num px-3 py-2.5 text-right text-muted">{f3(t.p0_mean)}</td>
                  <td className="num px-3 py-2.5 text-right font-medium">{f3(now)}</td>
                  <td className="px-3 py-2.5 text-right">
                    <Delta value={t.p0_mean !== null && now !== null ? now - t.p0_mean : null} />
                  </td>
                  <td className="px-3 py-2.5">{zoneOf(now) ? <ZoneBadge mean={now} /> : <Badge>未测</Badge>}</td>
                  <td className="num px-3 py-2.5 text-right text-muted">{t.solver_trace_count}</td>
                  <td className={cx('num px-3 py-2.5 text-right', t.error_count ? 'text-bad' : 'text-faint')}>{t.error_count}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {rows.length === 0 && <Empty>没有匹配的题目。</Empty>}
      </div>
      <div className="border-t border-line/10 px-4 py-2.5">
        <ZoneLegend />
      </div>
    </Panel>
  );
}
