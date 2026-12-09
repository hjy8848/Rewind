import { useEffect, useRef } from 'react';
import * as echarts from 'echarts/core';
import { BarChart, LineChart, ScatterChart } from 'echarts/charts';
import {
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  TooltipComponent,
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import type { EChartsCoreOption, ECharts } from 'echarts/core';
import { cssColor } from './theme';

echarts.use([
  BarChart,
  LineChart,
  ScatterChart,
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  TooltipComponent,
  CanvasRenderer,
]);

export interface ChartTokens {
  fg: string;
  muted: string;
  faint: string;
  line: string;
  grid: string;
  panel: string;
  accent: string;
  good: string;
  warn: string;
  bad: string;
  info: string;
  violet: string;
}

export function chartTokens(): ChartTokens {
  return {
    fg: cssColor('fg'),
    muted: cssColor('muted'),
    faint: cssColor('faint'),
    line: cssColor('line', 0.25),
    grid: cssColor('line', 0.08),
    panel: cssColor('panel'),
    accent: cssColor('accent'),
    good: cssColor('good'),
    warn: cssColor('warn'),
    bad: cssColor('bad'),
    info: cssColor('info'),
    violet: cssColor('violet'),
  };
}

export function axisStyle(t: ChartTokens) {
  return {
    axisLine: { lineStyle: { color: t.line } },
    axisTick: { show: false },
    axisLabel: { color: t.muted, fontSize: 11, fontFamily: 'JetBrains Mono, Consolas, monospace' },
    splitLine: { lineStyle: { color: t.grid } },
    nameTextStyle: { color: t.muted, fontSize: 11 },
  };
}

export function tooltipStyle(t: ChartTokens) {
  return {
    backgroundColor: t.panel,
    borderColor: t.line,
    borderWidth: 1,
    padding: [8, 10],
    textStyle: { color: t.fg, fontSize: 12 },
    extraCssText: 'box-shadow:0 8px 24px rgba(0,0,0,.18);border-radius:8px;',
  };
}

export type ChartHandle = { current: ECharts | null };

/** Mount an ECharts instance in `ref`, rebuild it from `build()` when `deps` change, resize with
 *  the container, and expose the instance so a panel can export it as a PNG. */
export function useChart(
  build: (t: ChartTokens) => EChartsCoreOption | null,
  deps: unknown[],
  theme: string,
  onClick?: (params: { dataIndex?: number; seriesName?: string; data?: unknown }) => void
) {
  const ref = useRef<HTMLDivElement | null>(null);
  const handle = useRef<ECharts | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const option = build(chartTokens());
    if (!option) {
      handle.current?.dispose();
      handle.current = null;
      return;
    }
    const chart = echarts.init(el, undefined, { renderer: 'canvas' });
    handle.current = chart;
    chart.setOption({ backgroundColor: 'transparent', animationDuration: 300, ...option });
    if (onClick) chart.on('click', onClick as never);
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(el);
    return () => {
      observer.disconnect();
      chart.dispose();
      handle.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, theme]);

  return { ref, handle };
}

export function exportChartPng(chart: ECharts | null, filename: string): void {
  if (!chart) return;
  const url = chart.getDataURL({ type: 'png', pixelRatio: 3, backgroundColor: cssColor('panel') });
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
}
