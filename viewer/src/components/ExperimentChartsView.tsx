import { useEffect, useMemo, useRef, useState } from 'react';
import * as echarts from 'echarts';
import { ArrowUpRight, CheckCircle2, Cpu, DollarSign, Layers, PlayCircle } from 'lucide-react';
import type { BudgetSummary, CalibrationProbeView, TaskDetail } from '../types';

interface Props {
  task: TaskDetail;
  budget: BudgetSummary;
  onOpenTrace: (traceId: string) => void;
}

function bandStatus(mean: number): { label: string; color: string } {
  if (mean >= 0.25 && mean <= 0.75) {
    return { label: 'Within range', color: 'text-emerald-400' };
  }
  if (mean < 0.25) {
    return { label: 'Below band (too hard)', color: 'text-rose-400' };
  }
  return { label: 'Above band (too easy)', color: 'text-amber-400' };
}

export function ExperimentChartsView({ task, budget, onOpenTrace }: Props) {
  const probes = useMemo(() => task.calibration?.probes ?? [], [task.calibration]);
  const [selectedK, setSelectedK] = useState<number | null>(null);
  const calChartRef = useRef<HTMLDivElement | null>(null);
  const stairChartRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const preferred =
      task.calibration?.k_star ??
      probes.find((p) => p.mean_reward >= 0.25 && p.mean_reward <= 0.75)?.k ??
      probes[0]?.k ??
      null;
    setSelectedK(preferred);
  }, [task.task_id, task.calibration?.k_star, probes]);

  const activeProbe: CalibrationProbeView | null = useMemo(
    () => probes.find((p) => p.k === selectedK) ?? probes[0] ?? null,
    [probes, selectedK]
  );

  // Calibration Profile ECharts
  useEffect(() => {
    if (!calChartRef.current || probes.length === 0) return;
    const chart = echarts.init(calChartRef.current);

    chart.setOption({
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#13141a',
        borderColor: 'rgba(255,255,255,0.12)',
        textStyle: { color: '#e4e4e7', fontSize: 12 },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const first = arr[0] as { dataIndex?: number };
          const p = probes[first?.dataIndex ?? 0];
          if (!p) return '';
          return `
            <div style="font-family:JetBrains Mono,monospace">
              <div style="color:#a1a1aa;margin-bottom:4px">Oracle prefix k=${p.k}</div>
              <div>Mean reward: <strong style="color:#f4f4f5">${p.mean_reward.toFixed(3)}</strong></div>
              <div style="color:#71717a">n=${p.n_rollouts} · std=${Math.sqrt(p.variance).toFixed(3)}</div>
            </div>
          `;
        },
      },
      grid: { top: 24, right: 20, bottom: 32, left: 44 },
      xAxis: {
        type: 'category',
        data: probes.map((p) => `k=${p.k}`),
        axisLine: { lineStyle: { color: 'rgba(255,255,255,0.1)' } },
        axisLabel: { color: '#a1a1aa', fontFamily: 'JetBrains Mono, monospace', fontSize: 11 },
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: 1,
        splitNumber: 4,
        splitLine: { lineStyle: { color: 'rgba(255,255,255,0.06)' } },
        axisLabel: { color: '#71717a', fontFamily: 'JetBrains Mono, monospace', fontSize: 11 },
      },
      series: [
        {
          name: 'Mean reward',
          type: 'line',
          smooth: 0.25,
          symbolSize: (val: number, params: { dataIndex: number }) => {
            void val;
            const p = probes[params.dataIndex];
            return p?.k === selectedK ? 12 : 8;
          },
          data: probes.map((p) => ({
            value: p.mean_reward,
            itemStyle: {
              color:
                p.k === selectedK
                  ? '#818cf8'
                  : p.mean_reward >= 0.25 && p.mean_reward <= 0.75
                    ? '#10b981'
                    : '#71717a',
              borderColor: '#09090b',
              borderWidth: 2,
            },
          })),
          lineStyle: { color: '#6366f1', width: 2.5 },
          areaStyle: {
            color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: 'rgba(99,102,241,0.22)' },
              { offset: 1, color: 'rgba(99,102,241,0.01)' },
            ]),
          },
          markArea: {
            silent: true,
            itemStyle: { color: 'rgba(16,185,129,0.08)' },
            label: {
              show: true,
              position: 'insideTopRight',
              color: '#6ee7b7',
              fontSize: 10.5,
              formatter: 'Calibration band [0.25, 0.75]',
            },
            data: [[{ yAxis: 0.25 }, { yAxis: 0.75 }]],
          },
        },
      ],
    });

    chart.on('click', (params: { dataIndex?: number }) => {
      if (params.dataIndex !== undefined && probes[params.dataIndex]) {
        setSelectedK(probes[params.dataIndex].k);
      }
    });

    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(calChartRef.current);
    return () => {
      observer.disconnect();
      chart.dispose();
    };
  }, [probes, selectedK]);

  // Staircase Progression ECharts
  useEffect(() => {
    if (!stairChartRef.current || task.staircase_history.length === 0) return;
    const chart = echarts.init(stairChartRef.current);
    const hist = task.staircase_history;

    chart.setOption({
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#13141a',
        borderColor: 'rgba(255,255,255,0.12)',
        textStyle: { color: '#e4e4e7', fontSize: 12 },
      },
      legend: {
        top: 0,
        left: 0,
        textStyle: { color: '#a1a1aa', fontSize: 11 },
      },
      grid: { top: 42, right: 48, bottom: 28, left: 44 },
      xAxis: {
        type: 'category',
        data: hist.map((h) => `S${h.step}`),
        axisLine: { lineStyle: { color: 'rgba(255,255,255,0.1)' } },
        axisLabel: { color: '#a1a1aa', fontFamily: 'JetBrains Mono, monospace', fontSize: 11 },
      },
      yAxis: [
        {
          type: 'value',
          name: 'k*',
          min: 0,
          max: Math.max(1, task.n_steps),
          interval: 1,
          nameTextStyle: { color: '#71717a', fontSize: 11 },
          splitLine: { lineStyle: { color: 'rgba(255,255,255,0.06)' } },
          axisLabel: { color: '#818cf8', fontFamily: 'JetBrains Mono, monospace', fontSize: 11 },
        },
        {
          type: 'value',
          name: 'Reward',
          min: 0,
          max: 1,
          nameTextStyle: { color: '#71717a', fontSize: 11 },
          splitLine: { show: false },
          axisLabel: { color: '#10b981', fontFamily: 'JetBrains Mono, monospace', fontSize: 11 },
        },
      ],
      series: [
        {
          name: 'k* (staircase)',
          type: 'line',
          step: 'end',
          yAxisIndex: 0,
          data: hist.map((h) => h.k_star),
          lineStyle: { color: '#818cf8', width: 2.5 },
          itemStyle: { color: '#818cf8' },
        },
        {
          name: 'Group mean reward',
          type: 'line',
          smooth: 0.2,
          yAxisIndex: 1,
          data: hist.map((h) => ({
            value: h.mean,
            itemStyle: { color: h.is_primary_k ? '#10b981' : '#f59e0b' },
          })),
          lineStyle: { color: '#10b981', width: 1.8, type: 'dashed' },
        },
      ],
    });

    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(stairChartRef.current);
    return () => {
      observer.disconnect();
      chart.dispose();
    };
  }, [task.staircase_history, task.n_steps]);

  const status = activeProbe ? bandStatus(activeProbe.mean_reward) : null;

  return (
    <div className="h-full overflow-y-auto bg-[#0b0c10] p-5">
      <div className="mx-auto max-w-6xl space-y-5">
        {/* Calibration Profile + Clickable Rollouts */}
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          <div className="lg:col-span-2 rounded-xl border border-white/[0.08] bg-[#101117] p-4">
            <div className="mb-3 flex items-center justify-between">
              <div>
                <h3 className="text-[13.5px] font-semibold text-zinc-100">Calibration profile</h3>
                <p className="text-[11.5px] text-zinc-500">
                  Oracle prefix p_k curve · click any k point to inspect its rollouts
                </p>
              </div>
              {activeProbe && (
                <span className="rounded-md border border-indigo-500/40 bg-indigo-500/15 px-2.5 py-0.5 font-mono text-xs font-semibold text-indigo-200 tabular-nums">
                  k={activeProbe.k}
                </span>
              )}
            </div>

            {probes.length > 0 ? (
              <div ref={calChartRef} className="h-64 w-full" />
            ) : (
              <div className="flex h-64 items-center justify-center text-xs text-zinc-500">
                No calibration probes recorded for this task.
              </div>
            )}
          </div>

          {/* Right Probe Inspector */}
          <div className="rounded-xl border border-white/[0.08] bg-[#101117] p-4 flex flex-col">
            <div className="flex items-center justify-between border-b border-white/[0.07] pb-3">
              <span className="text-[12.5px] font-semibold text-zinc-100">
                {activeProbe ? `Prefix k=${activeProbe.k}` : 'Probe Inspector'}
              </span>
              {task.calibration?.k_star === activeProbe?.k && (
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10.5px] font-medium text-emerald-300">
                  <CheckCircle2 className="h-3 w-3" />
                  Selected k*
                </span>
              )}
            </div>

            {activeProbe ? (
              <>
                <div className="grid grid-cols-2 gap-3 py-3 border-b border-white/[0.07]">
                  <div>
                    <div className="text-[11px] text-zinc-500">Mean reward</div>
                    <div className="mt-0.5 font-mono text-xl font-semibold text-zinc-100 tabular-nums">
                      {activeProbe.mean_reward.toFixed(3)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-zinc-500">Calibration band</div>
                    <div className={`mt-1 text-[12.5px] font-medium ${status?.color}`}>
                      {status?.label}
                    </div>
                  </div>
                </div>

                <div className="mt-3 flex-1">
                  <div className="mb-2 flex items-center justify-between">
                    <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                      Individual rollouts
                    </span>
                    <span className="text-[10.5px] text-zinc-600">Click to open trace</span>
                  </div>
                  <div className="space-y-1.5">
                    {activeProbe.rollouts.map((r) => {
                      const clickable = Boolean(r.trace_id);
                      return (
                        <button
                          key={r.run_index}
                          disabled={!clickable}
                          onClick={() => r.trace_id && onOpenTrace(r.trace_id)}
                          className={`flex w-full items-center justify-between rounded-lg border px-3 py-2 text-left transition-colors ${
                            clickable
                              ? 'border-white/[0.07] bg-[#0c0d12] hover:border-indigo-500/50 hover:bg-indigo-500/[0.07] cursor-pointer'
                              : 'border-white/[0.04] bg-[#0c0d12]/60 opacity-60 cursor-default'
                          }`}
                        >
                          <div className="flex items-center gap-2">
                            <PlayCircle
                              className={`h-3.5 w-3.5 ${
                                clickable ? 'text-indigo-400' : 'text-zinc-600'
                              }`}
                            />
                            <span className="text-[12.5px] text-zinc-200">Run {r.run_index}</span>
                          </div>
                          <div className="flex items-center gap-2">
                            <span
                              className={`font-mono text-[12.5px] font-semibold tabular-nums ${
                                r.reward >= 1.0
                                  ? 'text-emerald-400'
                                  : r.reward >= 0.25
                                    ? 'text-amber-300'
                                    : 'text-rose-400'
                              }`}
                            >
                              {r.reward.toFixed(2)}
                            </span>
                            {clickable && <ArrowUpRight className="h-3.5 w-3.5 text-zinc-500" />}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              </>
            ) : (
              <div className="flex flex-1 items-center justify-center text-xs text-zinc-500">
                No probe data available.
              </div>
            )}
          </div>
        </div>

        {/* Staircase Progression + Budget Ledger */}
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          <div className="lg:col-span-2 rounded-xl border border-white/[0.08] bg-[#101117] p-4">
            <div className="mb-2">
              <h3 className="text-[13.5px] font-semibold text-zinc-100">
                Staircase rewind progression
              </h3>
              <p className="text-[11.5px] text-zinc-500">
                Online k* step-down across training steps (emerald: 75% primary · amber: 25% mix)
              </p>
            </div>
            {task.staircase_history.length > 0 ? (
              <div ref={stairChartRef} className="h-56 w-full" />
            ) : (
              <div className="flex h-56 items-center justify-center text-xs text-zinc-500">
                No training staircase history recorded for this task yet.
              </div>
            )}
          </div>

          <div className="rounded-xl border border-white/[0.08] bg-[#101117] p-4">
            <h3 className="text-[13.5px] font-semibold text-zinc-100">Run budget ledger</h3>
            <p className="text-[11.5px] text-zinc-500 mb-3">
              Unified accounting across all phases
            </p>
            <div className="grid grid-cols-3 gap-2 mb-4">
              <div className="rounded-lg border border-white/[0.06] bg-[#0c0d12] p-2.5">
                <div className="flex items-center gap-1 text-[10.5px] text-zinc-500">
                  <Cpu className="h-3 w-3 text-indigo-400" />
                  <span>GPU hrs</span>
                </div>
                <div className="mt-1 font-mono text-sm font-semibold text-zinc-100 tabular-nums">
                  {budget.total_gpu_hours.toFixed(2)}
                </div>
              </div>
              <div className="rounded-lg border border-white/[0.06] bg-[#0c0d12] p-2.5">
                <div className="flex items-center gap-1 text-[10.5px] text-zinc-500">
                  <Layers className="h-3 w-3 text-emerald-400" />
                  <span>Rollouts</span>
                </div>
                <div className="mt-1 font-mono text-sm font-semibold text-zinc-100 tabular-nums">
                  {budget.total_rollouts}
                </div>
              </div>
              <div className="rounded-lg border border-white/[0.06] bg-[#0c0d12] p-2.5">
                <div className="flex items-center gap-1 text-[10.5px] text-zinc-500">
                  <DollarSign className="h-3 w-3 text-amber-400" />
                  <span>API</span>
                </div>
                <div className="mt-1 font-mono text-sm font-semibold text-zinc-100 tabular-nums">
                  ${budget.total_api_cost_usd.toFixed(2)}
                </div>
              </div>
            </div>

            <div className="space-y-2">
              {budget.by_phase.map((row) => (
                <div
                  key={row.phase}
                  className="flex items-center justify-between rounded-md border border-white/[0.05] bg-[#0c0d12] px-3 py-1.5 text-[12px]"
                >
                  <span className="font-mono text-zinc-300">{row.phase}</span>
                  <div className="flex items-center gap-3 font-mono text-[11px] text-zinc-400 tabular-nums">
                    <span>{row.gpu_hours.toFixed(2)}h</span>
                    <span>{row.rollouts}r</span>
                    <span>${row.api_cost_usd.toFixed(2)}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
