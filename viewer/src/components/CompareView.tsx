import { useEffect, useState } from 'react';
import { AlertTriangle, GitCompareArrows } from 'lucide-react';
import { api } from '../api';
import type { RunMetrics, RunOverview, RunSummary } from '../types';
import { downloadText, f2, f3, mean, pct, scoreOf, toCsv } from '../lib/format';
import { axisStyle, exportChartPng, tooltipStyle, useChart, type ChartTokens } from '../lib/charts';
import { Delta, Empty, ExportButton, Loading, Panel, cx } from './ui';

interface Props {
  runs: RunSummary[];
  a: string;
  b: string;
  theme: string;
  onChange: (patch: { run?: string; vs?: string }) => void;
}

interface Side {
  overview: RunOverview;
  metrics: RunMetrics;
}

function summarize(s: Side) {
  const tasks = s.overview.tasks;
  const valid = s.metrics.curve.reduce((x, c) => x + c.valid_groups, 0);
  const groups = s.metrics.curve.reduce((x, c) => x + c.groups, 0);
  const judged = s.metrics.admitted + s.metrics.rejected;
  const p0 = mean(tasks.map((t) => t.p0_mean));
  const now = mean(tasks.map(scoreOf));
  const gpu = s.overview.budget.total_gpu_hours;
  const gain = p0 !== null && now !== null ? now - p0 : null;
  return {
    tasks: tasks.length,
    admitRate: judged ? s.metrics.admitted / judged : null,
    p0,
    now,
    gain,
    validFraction: groups ? valid / groups : null,
    validGroups: valid,
    meanK: mean(tasks.map((t) => t.k_star)),
    gpu,
    rollouts: s.overview.budget.total_rollouts,
    cost: s.overview.budget.total_api_cost_usd,
    validPerGpu: gpu > 0 ? valid / gpu : null,
    gainPerGpu: gpu > 0 && gain !== null ? gain / gpu : null,
  };
}

type Direction = 'up' | 'down' | 'none';
const ROWS: { key: keyof ReturnType<typeof summarize>; label: string; fmt: (v: number | null) => string; dir: Direction; hint?: string }[] = [
  { key: 'tasks', label: '题目数', fmt: (v) => (v === null ? '—' : String(v)), dir: 'none' },
  { key: 'admitRate', label: '准入率', fmt: pct, dir: 'up' },
  { key: 'p0', label: 'p0 均值', fmt: f3, dir: 'none', hint: '不给前缀时的平均奖励，反映题目本身难度' },
  { key: 'now', label: '当前均值', fmt: f3, dir: 'up' },
  { key: 'gain', label: '相对 p0 的提升', fmt: (v) => (v === null ? '—' : `${v >= 0 ? '+' : ''}${v.toFixed(3)}`), dir: 'up' },
  { key: 'validFraction', label: '有效组占比', fmt: pct, dir: 'up', hint: '组内奖励方差大于 0 的 rollout 组占比' },
  { key: 'validGroups', label: '有效组总数', fmt: (v) => (v === null ? '—' : String(v)), dir: 'up' },
  { key: 'meanK', label: '平均 k*', fmt: f2, dir: 'none' },
  { key: 'gpu', label: 'GPU 小时', fmt: f2, dir: 'down' },
  { key: 'rollouts', label: 'rollout 总数', fmt: (v) => (v === null ? '—' : String(v)), dir: 'none' },
  { key: 'cost', label: 'API 花费 ($)', fmt: f2, dir: 'down' },
  { key: 'validPerGpu', label: '每 GPU 小时的有效组', fmt: f2, dir: 'up', hint: '同预算下的信号效率，是 REWIND 对 B1 的核心对比' },
  { key: 'gainPerGpu', label: '每 GPU 小时的提升', fmt: (v) => (v === null ? '—' : v.toFixed(4)), dir: 'up' },
];

export function CompareView({ runs, a, b, theme, onChange }: Props) {
  const [sides, setSides] = useState<{ a: Side | null; b: Side | null }>({ a: null, b: null });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!a || !b) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    const load = async (id: string): Promise<Side> => {
      const [overview, metrics] = await Promise.all([api.getOverview(id), api.getMetrics(id)]);
      return { overview, metrics };
    };
    Promise.all([load(a), load(b)])
      .then(([sa, sb]) => !cancelled && setSides({ a: sa, b: sb }))
      .catch((e: Error) => !cancelled && setError(e.message))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [a, b]);

  const sa = sides.a ? summarize(sides.a) : null;
  const sb = sides.b ? summarize(sides.b) : null;
  const labelA = runs.find((r) => r.run_id === a)?.condition ?? a;
  const labelB = runs.find((r) => r.run_id === b)?.condition ?? b;
  const budgetGap = sa && sb && Math.max(sa.gpu, sb.gpu) > 0 ? Math.abs(sa.gpu - sb.gpu) / Math.max(sa.gpu, sb.gpu) : 0;

  const select = (value: string, key: 'run' | 'vs') => (
    <select
      value={value}
      onChange={(e) => onChange({ [key]: e.target.value })}
      className="rounded-md border border-line/10 bg-panel px-2.5 py-1.5 text-sm focus:border-accent/50 focus:outline-none"
    >
      <option value="">选择 run</option>
      {runs.map((r) => (
        <option key={r.run_id} value={r.run_id}>
          {r.condition} · {r.run_id}
        </option>
      ))}
    </select>
  );

  const exportCsv = () =>
    sa &&
    sb &&
    downloadText(
      'rewind-compare.csv',
      toCsv([['metric', labelA, labelB], ...ROWS.map((r) => [r.label, sa[r.key] as number | null, sb[r.key] as number | null])])
    );

  return (
    <div className="scroll-thin h-full overflow-y-auto">
      <div className="mx-auto max-w-[1400px] space-y-4 p-5">
        <div className="rise flex flex-wrap items-center gap-3">
          <GitCompareArrows className="h-5 w-5 text-accent" />
          <h1 className="text-lg font-semibold">条件对比</h1>
          <span className="flex items-center gap-2">
            <span className="text-xs font-semibold text-info">A</span>
            {select(a, 'run')}
            <span className="text-faint">vs</span>
            <span className="text-xs font-semibold text-warn">B</span>
            {select(b, 'vs')}
          </span>
          {sa && sb && (
            <button className="btn ml-auto" onClick={exportCsv}>
              导出 CSV
            </button>
          )}
        </div>

        {runs.length < 2 ? (
          <Empty className="panel">
            只有一个 run，没法对比。
            <span className="text-xs text-faint">用 --runs-dir 指向同时包含 B1 和 REWIND 两个 run 目录的位置。</span>
          </Empty>
        ) : !a || !b ? (
          <Empty className="panel">选择 A 和 B 两个 run 开始对比。</Empty>
        ) : loading && !sa ? (
          <Loading />
        ) : error ? (
          <Empty className="panel">
            <span className="text-bad">读取失败</span>
            <span className="text-xs">{error}</span>
          </Empty>
        ) : sa && sb && sides.a && sides.b ? (
          <>
            {budgetGap > 0.15 && (
              <div className="flex items-start gap-3 rounded-xl border border-warn/30 bg-warn/[0.08] px-4 py-3 text-sm">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-warn" />
                <span>
                  两个 run 的 GPU 小时相差 <b className="num">{(budgetGap * 100).toFixed(0)}%</b>（A {sa.gpu.toFixed(2)} h，B {sb.gpu.toFixed(2)} h）。
                  规格要求所有条件在同一预算下比较，请优先看下方“每 GPU 小时”的两行和累计预算曲线。
                </span>
              </div>
            )}

            <Panel title="指标对比" sub="B 相对 A 的变化；绿色表示 B 在该指标上更好，红色表示更差，灰色表示该指标没有好坏方向。" bodyClassName="px-0 pb-0">
              <table className="w-full text-sm">
                <thead className="border-y border-line/10 bg-raised/60 text-xs text-muted">
                  <tr>
                    <th className="px-4 py-2 text-left font-medium">指标</th>
                    <th className="px-4 py-2 text-right font-medium text-info">A · {labelA}</th>
                    <th className="px-4 py-2 text-right font-medium text-warn">B · {labelB}</th>
                    <th className="px-4 py-2 text-right font-medium">B − A</th>
                  </tr>
                </thead>
                <tbody>
                  {ROWS.map((r) => {
                    const va = sa[r.key] as number | null;
                    const vb = sb[r.key] as number | null;
                    return (
                      <tr key={r.key} className={cx('border-b border-line/[0.06]', (r.key === 'validPerGpu' || r.key === 'gainPerGpu') && 'bg-accent/[0.04]')}>
                        <td className="px-4 py-2.5" title={r.hint}>
                          {r.label}
                          {r.hint && <span className="ml-2 text-xs text-faint">{r.hint}</span>}
                        </td>
                        <td className="num px-4 py-2.5 text-right">{r.fmt(va)}</td>
                        <td className="num px-4 py-2.5 text-right font-medium">{r.fmt(vb)}</td>
                        <td className="px-4 py-2.5 text-right">
                          <Delta value={va !== null && vb !== null ? vb - va : null} digits={r.key === 'gainPerGpu' ? 4 : 2} goodWhen={r.dir} />
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </Panel>

            <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
              <CurveChart
                title="有效组占比 · 按训练步"
                sub="越高说明每一步里有更多 rollout 组带梯度"
                file="compare-valid-fraction.png"
                theme={theme}
                labelA={labelA}
                labelB={labelB}
                a={sides.a.metrics.curve.map((c) => [c.step, c.valid_fraction])}
                b={sides.b.metrics.curve.map((c) => [c.step, c.valid_fraction])}
                xName="训练步"
                yMax={1}
                percent
              />
              <CurveChart
                title="平均奖励 · 按训练步"
                sub="solver 在训练组上的平均奖励"
                file="compare-mean-reward.png"
                theme={theme}
                labelA={labelA}
                labelB={labelB}
                a={sides.a.metrics.curve.filter((c) => c.mean_reward !== null).map((c) => [c.step, c.mean_reward as number])}
                b={sides.b.metrics.curve.filter((c) => c.mean_reward !== null).map((c) => [c.step, c.mean_reward as number])}
                xName="训练步"
                yMax={1}
              />
              <CurveChart
                title="累计 rollout · 按累计 GPU 小时"
                sub="同样的 GPU 小时下，谁产出的 rollout 更多（预算对齐视角）"
                file="compare-budget.png"
                theme={theme}
                labelA={labelA}
                labelB={labelB}
                a={sides.a.metrics.cumulative.map((c) => [c.gpu_hours, c.rollouts])}
                b={sides.b.metrics.cumulative.map((c) => [c.gpu_hours, c.rollouts])}
                xName="累计 GPU 小时"
              />
              <Histogram a={sides.a.overview} b={sides.b.overview} labelA={labelA} labelB={labelB} theme={theme} />
            </div>
          </>
        ) : null}
      </div>
    </div>
  );
}

function CurveChart({
  title, sub, file, theme, labelA, labelB, a, b, xName, yMax, percent,
}: {
  title: string;
  sub: string;
  file: string;
  theme: string;
  labelA: string;
  labelB: string;
  a: number[][];
  b: number[][];
  xName: string;
  yMax?: number;
  percent?: boolean;
}) {
  const has = a.length > 0 || b.length > 0;
  const { ref, handle } = useChart(
    (t: ChartTokens) =>
      !has
        ? null
        : {
            grid: { top: 36, right: 20, bottom: 40, left: 52 },
            legend: { top: 0, left: 0, textStyle: { color: t.muted, fontSize: 12 }, itemWidth: 16, itemHeight: 8 },
            tooltip: {
              trigger: 'axis',
              ...tooltipStyle(t),
              valueFormatter: (v: number) => (percent ? `${(v * 100).toFixed(0)}%` : v.toFixed(3)),
            },
            xAxis: { type: 'value', name: xName, nameLocation: 'middle', nameGap: 26, ...axisStyle(t), splitLine: { show: false } },
            yAxis: {
              type: 'value',
              min: 0,
              max: yMax,
              ...axisStyle(t),
              axisLabel: { ...axisStyle(t).axisLabel, formatter: percent ? (v: number) => `${(v * 100).toFixed(0)}%` : undefined },
            },
            series: [
              { name: `A · ${labelA}`, type: 'line', smooth: 0.15, symbol: 'none', data: a, lineStyle: { color: t.info, width: 2.5 }, itemStyle: { color: t.info } },
              { name: `B · ${labelB}`, type: 'line', smooth: 0.15, symbol: 'none', data: b, lineStyle: { color: t.warn, width: 2.5 }, itemStyle: { color: t.warn } },
            ],
          },
    [a, b, labelA, labelB],
    theme
  );
  return (
    <Panel title={title} sub={sub} actions={has ? <ExportButton onClick={() => exportChartPng(handle.current, file)} /> : null}>
      {has ? <div ref={ref} className="h-[270px] w-full" /> : <Empty>两个 run 都没有这项数据。</Empty>}
    </Panel>
  );
}

function Histogram({ a, b, labelA, labelB, theme }: { a: RunOverview; b: RunOverview; labelA: string; labelB: string; theme: string }) {
  const bins = Array.from({ length: 10 }, (_, i) => i / 10);
  const count = (o: RunOverview) => {
    const out = new Array(10).fill(0);
    o.tasks.forEach((t) => {
      const s = scoreOf(t);
      if (s !== null) out[Math.min(9, Math.floor(s * 10))]++;
    });
    return out;
  };
  const ca = count(a);
  const cb = count(b);
  const has = ca.some(Boolean) || cb.some(Boolean);
  const { ref, handle } = useChart(
    (t: ChartTokens) =>
      !has
        ? null
        : {
            grid: { top: 36, right: 20, bottom: 40, left: 44 },
            legend: { top: 0, left: 0, textStyle: { color: t.muted, fontSize: 12 }, itemWidth: 12, itemHeight: 8 },
            tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, ...tooltipStyle(t) },
            xAxis: {
              type: 'category',
              name: '当前平均奖励',
              nameLocation: 'middle',
              nameGap: 26,
              data: bins.map((v) => `${v.toFixed(1)}–${(v + 0.1).toFixed(1)}`),
              ...axisStyle(t),
              splitLine: { show: false },
              axisLabel: { ...axisStyle(t).axisLabel, fontSize: 10 },
            },
            yAxis: { type: 'value', minInterval: 1, name: '题目数', ...axisStyle(t) },
            series: [
              { name: `A · ${labelA}`, type: 'bar', data: ca, itemStyle: { color: t.info, borderRadius: [3, 3, 0, 0] }, barMaxWidth: 16 },
              {
                name: `B · ${labelB}`,
                type: 'bar',
                data: cb,
                itemStyle: { color: t.warn, borderRadius: [3, 3, 0, 0] },
                barMaxWidth: 16,
                markArea: { silent: true, itemStyle: { color: t.good, opacity: 0.08 }, data: [[{ xAxis: '0.2–0.3' }, { xAxis: '0.7–0.8' }]] },
              },
            ],
          },
    [ca, cb, labelA, labelB],
    theme
  );
  return (
    <Panel
      title="题目当前奖励分布"
      sub="绿带是可学区间。分布越集中在绿带里，说明训练池里可学的题越多。"
      actions={has ? <ExportButton onClick={() => exportChartPng(handle.current, 'compare-distribution.png')} /> : null}
    >
      {has ? <div ref={ref} className="h-[270px] w-full" /> : <Empty>没有可画的奖励数据。</Empty>}
    </Panel>
  );
}
