import { useEffect, useMemo, useState } from 'react';
import { ArrowUpRight, CheckCircle2, CircleSlash, PlayCircle, TrendingDown, TrendingUp } from 'lucide-react';
import type { CalibrationProbeView, TaskDetail } from '../types';
import {
  BAND_HI,
  BAND_LO,
  f2,
  f3,
  rewardClass,
  signed,
  std,
  ZONE_LABEL,
  zoneOf,
  ZONE_VAR,
} from '../lib/format';
import { exportChartPng, tooltipStyle, axisStyle, useChart } from '../lib/charts';
import { KLadder } from './KLadder';
import { Badge, Empty, ExportButton, Panel, ZoneBadge, ZoneLegend, cx } from './ui';

interface Props {
  task: TaskDetail;
  theme: string;
  onOpenTrace: (traceId: string) => void;
}

function verdict(task: TaskDetail): { tone: 'good' | 'warn' | 'bad' | 'neutral'; headline: string; detail: string } {
  const cal = task.calibration;
  if (!cal) {
    return { tone: 'neutral', headline: '这道题还没有校准记录', detail: '运行校准（full sweep 或 calibrator）后，这里会显示它的 k 阶梯和准入结论。' };
  }
  if (!cal.admitted) {
    return {
      tone: 'bad',
      headline: '未被准入训练池',
      detail: cal.reject_reason
        ? `原因：${cal.reject_reason}`
        : `没有任何可起跑的 k 让平均奖励落进 ${BAND_LO}–${BAND_HI}。`,
    };
  }
  const k = cal.k_star ?? 0;
  const atK = cal.probes.find((p) => p.k === k)?.mean_reward;
  const p0 = cal.p0_mean;
  if (k === 0) {
    return {
      tone: 'good',
      headline: 'k* = 0：不给前缀也在可学区间内',
      detail: `p0 = ${f2(p0)}，直接从头训练，不需要回退。`,
    };
  }
  return {
    tone: 'good',
    headline: `从 oracle 第 ${k} 步之后起跑（k* = ${k}）`,
    detail: `不给前缀时平均奖励只有 ${f2(p0)}，${zoneOf(p0) ? ZONE_LABEL[zoneOf(p0)!] : '—'}；先执行 oracle 前 ${k} 步后升到 ${f2(atK)}，落进可学区间。`,
  };
}

export function CalibrationView({ task, theme, onOpenTrace }: Props) {
  const cal = task.calibration;
  const probes = useMemo(() => cal?.probes ?? [], [cal]);
  const [selectedK, setSelectedK] = useState<number | null>(null);

  useEffect(() => {
    setSelectedK(
      cal?.k_star ??
        probes.find((p) => p.mean_reward >= BAND_LO && p.mean_reward <= BAND_HI)?.k ??
        probes[0]?.k ??
        null
    );
  }, [task.task_id, cal?.k_star, probes]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      const ks = probes.map((p) => p.k);
      if (!ks.length) return;
      const i = Math.max(0, ks.indexOf(selectedK ?? ks[0]));
      const next = e.key === 'ArrowRight' ? Math.min(ks.length - 1, i + 1) : Math.max(0, i - 1);
      setSelectedK(ks[next]);
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [probes, selectedK]);

  const active: CalibrationProbeView | null = probes.find((p) => p.k === selectedK) ?? null;
  const v = verdict(task);
  const p0 = cal?.p0_mean ?? task.p0_mean;
  const toneBox = {
    good: 'border-good/30 bg-good/[0.07]',
    bad: 'border-bad/30 bg-bad/[0.07]',
    warn: 'border-warn/30 bg-warn/[0.07]',
    neutral: 'border-line/10 bg-raised',
  }[v.tone];
  const ToneIcon = v.tone === 'bad' ? CircleSlash : CheckCircle2;
  const toneText = { good: 'text-good', bad: 'text-bad', warn: 'text-warn', neutral: 'text-muted' }[v.tone];

  return (
    <div className="scroll-thin h-full overflow-y-auto">
      <div className="mx-auto max-w-[1400px] space-y-4 p-5">
        {/* Verdict */}
        <div className={cx('rise flex flex-wrap items-center justify-between gap-4 rounded-xl border px-5 py-4', toneBox)}>
          <div className="flex min-w-0 items-start gap-3">
            <ToneIcon className={cx('mt-0.5 h-5 w-5 shrink-0', toneText)} />
            <div className="min-w-0">
              <div className="text-[15px] font-semibold">{v.headline}</div>
              <div className="mt-0.5 text-sm text-muted">{v.detail}</div>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {cal && <Badge tone={cal.admitted ? 'good' : 'bad'}>{cal.admitted ? '已准入' : '已拒绝'}</Badge>}
            <Badge>
              k* <span className="num">{task.k_star}</span>
              {task.n_steps > 0 && <span className="num text-faint"> / {task.n_steps} 步</span>}
            </Badge>
            <Badge>
              p0 <span className="num">{f2(p0)}</span>
            </Badge>
            {cal && (
              <Badge>
                校准 <span className="num">{cal.total_cal_rollouts}</span> 次 rollout
              </Badge>
            )}
            {task.initial_k_star !== task.k_star && (
              <Badge tone="accent">
                训练中 k* <span className="num">{task.initial_k_star} → {task.k_star}</span>
              </Badge>
            )}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_380px]">
          <Panel
            title="k 阶梯：给 solver 多少 oracle 前缀，它才开始学得动？"
            sub="横轴是预先执行的 oracle 步数 k，纵轴是 solver 的平均奖励。每个点是一次 rollout。"
            actions={<ZoneLegend />}
          >
            {probes.length > 0 ? (
              <KLadder task={task} selectedK={selectedK} onSelectK={setSelectedK} />
            ) : (
              <Empty>
                <CircleSlash className="h-5 w-5 text-faint" />
                没有校准探测数据，无法画 k 阶梯。
              </Empty>
            )}
          </Panel>

          <ProbeInspector probe={active} task={task} p0={p0} onOpenTrace={onOpenTrace} />
        </div>

        <StaircasePanel task={task} theme={theme} />
      </div>
    </div>
  );
}

function ProbeInspector({
  probe,
  task,
  p0,
  onOpenTrace,
}: {
  probe: CalibrationProbeView | null;
  task: TaskDetail;
  p0: number | null;
  onOpenTrace: (id: string) => void;
}) {
  if (!probe) {
    return (
      <Panel title="探测详情">
        <Empty>点击左侧阶梯中的一列，查看这个 k 的每次 rollout。</Empty>
      </Panel>
    );
  }
  const step = task.oracle_steps.find((s) => s.index === probe.k);
  const isStar = task.calibration?.k_star === probe.k;
  const linked = probe.rollouts.filter((r) => r.trace_id);
  const worst = [...linked].sort((a, b) => a.reward - b.reward)[0];
  const best = [...linked].sort((a, b) => b.reward - a.reward)[0];
  const sd = std(probe.rewards);
  const gain = p0 !== null && p0 !== undefined ? probe.mean_reward - p0 : null;

  return (
    <Panel
      title={
        <span className="flex items-center gap-2">
          k = {probe.k}
          {isStar && <Badge tone="good">k* 起点</Badge>}
        </span>
      }
      sub={
        probe.k === 0
          ? '不执行任何 oracle 步骤，从头开始'
          : `已执行 oracle 第 1–${probe.k} 步${step ? `（最后一步：${step.title}）` : ''}`
      }
    >
      <div className="grid grid-cols-3 gap-2">
        <Metric label="平均奖励" value={f3(probe.mean_reward)} cls={rewardClass(probe.mean_reward)} />
        <Metric label="标准差" value={f3(sd)} />
        <Metric label="相对 p0" value={gain === null ? '—' : signed(gain)} cls={gain && gain > 0 ? 'text-good' : ''} />
      </div>
      <div className="mt-2">
        <ZoneBadge mean={probe.mean_reward} />
        {sd === 0 && (
          <span className="ml-2 text-xs text-warn" title="组内奖励全部相同，没有优势信号">
            方差为 0，无梯度信号
          </span>
        )}
      </div>

      <div className="mt-4 flex items-center justify-between">
        <span className="eyebrow">每次 rollout（{probe.rollouts.length}）</span>
        <div className="flex gap-1">
          {worst && (
            <button className="btn" onClick={() => onOpenTrace(worst.trace_id!)} title="打开奖励最低的一条轨迹">
              <TrendingDown className="h-3.5 w-3.5" />
              最差
            </button>
          )}
          {best && best !== worst && (
            <button className="btn" onClick={() => onOpenTrace(best.trace_id!)} title="打开奖励最高的一条轨迹">
              <TrendingUp className="h-3.5 w-3.5" />
              最好
            </button>
          )}
        </div>
      </div>
      <ul className="mt-2 space-y-1">
        {probe.rollouts.map((r) => {
          const clickable = Boolean(r.trace_id);
          const zone = zoneOf(r.reward)!;
          return (
            <li key={r.run_index}>
              <button
                disabled={!clickable}
                onClick={() => r.trace_id && onOpenTrace(r.trace_id)}
                className={cx(
                  'group flex w-full items-center gap-3 rounded-lg border border-line/10 px-3 py-2 text-left transition-colors',
                  clickable ? 'hover:border-accent/40 hover:bg-accent/[0.05]' : 'opacity-60'
                )}
              >
                <PlayCircle className={cx('h-4 w-4 shrink-0', clickable ? 'text-accent' : 'text-faint')} />
                <span className="w-12 shrink-0 text-sm text-fg">第 {r.run_index} 次</span>
                <span className="relative h-2 min-w-0 flex-1 overflow-hidden rounded-full bg-line/10">
                  <span
                    className="absolute inset-y-0 left-0 rounded-full"
                    style={{ width: `${Math.max(2, r.reward * 100)}%`, background: `rgb(${ZONE_VAR[zone]})` }}
                  />
                </span>
                <span className={cx('num w-11 shrink-0 text-right text-sm font-semibold', rewardClass(r.reward))}>
                  {r.reward.toFixed(2)}
                </span>
                {clickable && <ArrowUpRight className="h-3.5 w-3.5 shrink-0 text-faint group-hover:text-accent" />}
              </button>
            </li>
          );
        })}
      </ul>
    </Panel>
  );
}

function Metric({ label, value, cls }: { label: string; value: string; cls?: string }) {
  return (
    <div className="rounded-lg border border-line/10 bg-raised/60 px-3 py-2">
      <div className="text-[11px] text-muted">{label}</div>
      <div className={cx('num text-lg font-semibold', cls)}>{value}</div>
    </div>
  );
}

function StaircasePanel({ task, theme }: { task: TaskDetail; theme: string }) {
  const hist = task.staircase_history;
  const { ref, handle } = useChart(
    (t) => {
      if (!hist.length) return null;
      const kMax = Math.max(1, task.n_steps - 1, ...hist.map((h) => h.k_star), ...hist.map((h) => h.k));
      const zoneColor = (r: number) =>
        r < BAND_LO ? t.bad : r > BAND_HI ? t.warn : t.good;
      return {
        tooltip: {
          trigger: 'axis',
          ...tooltipStyle(t),
          formatter: (params: { dataIndex?: number }[] | { dataIndex?: number }) => {
            const first = (Array.isArray(params) ? params[0] : params) as { axisValue?: number };
            const h = hist.find((p) => p.step === first.axisValue);
            if (!h) return '';
            return `<div style="font-family:JetBrains Mono,monospace;font-size:12px">
              <b>训练步 ${h.step}</b><br/>
              k* = ${h.k_star} · 本组从 k = ${h.k} 起跑${h.is_primary_k ? '（主训练组）' : '（25% 混合组）'}<br/>
              组内均值 ${h.mean === null ? '—' : h.mean.toFixed(3)} · ${h.valid_group ? '有效组' : '无效组（方差为 0）'}<br/>
              奖励 ${h.rewards.map((r) => r.toFixed(2)).join(', ') || '—'}</div>`;
          },
        },
        grid: { top: 30, right: 56, bottom: 36, left: 52 },
        xAxis: {
          type: 'value',
          name: '训练步',
          nameLocation: 'middle',
          nameGap: 24,
          min: (v: { min: number }) => Math.floor(v.min) - 0.5,
          max: (v: { max: number }) => Math.ceil(v.max) + 0.5,
          minInterval: 1,
          ...axisStyle(t),
          // the half-step padding at both ends is only breathing room; do not label it
          axisLabel: { ...axisStyle(t).axisLabel, formatter: (v: number) => (Number.isInteger(v) ? String(v) : '') },
          splitLine: { show: false },
        },
        yAxis: [
          {
            type: 'value',
            name: 'k*',
            min: 0,
            max: kMax,
            interval: 1,
            ...axisStyle(t),
            axisLabel: { ...axisStyle(t).axisLabel, color: t.accent },
          },
          {
            type: 'value',
            name: '奖励',
            min: 0,
            max: 1,
            ...axisStyle(t),
            splitLine: { show: false },
          },
        ],
        series: [
          {
            name: '可学区间',
            type: 'line',
            yAxisIndex: 1,
            data: [],
            silent: true,
            markArea: {
              silent: true,
              itemStyle: { color: t.good, opacity: 0.08 },
              data: [[{ yAxis: BAND_LO }, { yAxis: BAND_HI }]],
            },
          },
          {
            name: 'k*（阶梯）',
            type: 'line',
            step: 'end',
            yAxisIndex: 0,
            data: hist.map((h) => [h.step, h.k_star]),
            symbol: 'none',
            lineStyle: { color: t.accent, width: 2.5 },
          },
          {
            name: '每次 rollout',
            type: 'scatter',
            yAxisIndex: 1,
            symbolSize: 6,
            data: hist.flatMap((h) =>
              h.rewards.map((r) => ({ value: [h.step, r], itemStyle: { color: zoneColor(r), opacity: 0.55 } }))
            ),
          },
          {
            name: '组内均值',
            type: 'line',
            yAxisIndex: 1,
            data: hist
              .filter((h) => h.mean !== null)
              .map((h) => ({
                value: [h.step, h.mean],
                symbol: h.valid_group ? 'circle' : 'emptyCircle',
                itemStyle: { color: h.is_primary_k ? t.fg : t.violet },
              })),
            symbolSize: 9,
            lineStyle: { color: t.faint, width: 1.5, type: 'dashed' },
          },
        ],
      };
    },
    [hist, task.n_steps],
    theme
  );

  return (
    <Panel
      title="训练中的阶梯：k* 随训练怎么移动"
      sub="蓝色实线是 k*（左轴）。点是每次 rollout 的奖励，虚线是组内均值（右轴）。实心 = 有效组（方差大于 0，能产生梯度），空心 = 无效组。"
      actions={hist.length > 0 ? <ExportButton onClick={() => exportChartPng(handle.current, `${task.task_id}-staircase.png`)} /> : null}
    >
      {hist.length > 0 ? (
        <div ref={ref} className="h-[280px] w-full" />
      ) : (
        <Empty>
          这道题还没有训练期的 rollout 记录。
          <span className="text-xs text-faint">开始训练后，k* 的回退和前进会出现在这里。</span>
        </Empty>
      )}
    </Panel>
  );
}
