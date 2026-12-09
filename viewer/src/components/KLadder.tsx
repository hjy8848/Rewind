import { useEffect, useMemo, useRef, useState } from 'react';
import type { TaskDetail } from '../types';
import { BAND_HI, BAND_LO, f2, zoneOf, ZONE_VAR } from '../lib/format';

interface Props {
  task: TaskDetail;
  selectedK: number | null;
  onSelectK: (k: number) => void;
}

const H = 330;
const M = { top: 34, right: 18, bottom: 74, left: 46 };

/** The picture the whole method rests on: for each oracle prefix length k, how well does the
 *  solver do once the first k oracle steps are already executed? Each dot is one rollout, the bar
 *  is the mean, the green band is the learnable zone, and k* is the first k that lands inside it. */
export function KLadder({ task, selectedK, onSelectK }: Props) {
  const wrap = useRef<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(720);
  const [hoverK, setHoverK] = useState<number | null>(null);

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(Math.max(360, el.clientWidth)));
    ro.observe(el);
    setWidth(Math.max(360, el.clientWidth));
    return () => ro.disconnect();
  }, []);

  const probes = task.calibration?.probes ?? [];
  const probeByK = useMemo(() => new Map(probes.map((p) => [p.k, p])), [probes]);
  const kStar = task.calibration?.k_star ?? task.k_star;
  const startable = useMemo(() => new Set(task.startable_k), [task.startable_k]);
  const stepTitle = useMemo(
    () => new Map(task.oracle_steps.map((s) => [s.index, s.title])),
    [task.oracle_steps]
  );

  const kMax = Math.max(1, task.n_steps - 1, ...probes.map((p) => p.k), ...task.startable_k);
  const ks = Array.from({ length: kMax + 1 }, (_, i) => i);
  const plotW = width - M.left - M.right;
  const plotH = H - M.top - M.bottom;
  const colW = plotW / ks.length;
  const x = (k: number) => M.left + (k + 0.5) * colW;
  const y = (v: number) => M.top + (1 - v) * plotH;
  const maxChars = Math.max(4, Math.floor(colW / 6.4));

  const means = ks.filter((k) => probeByK.has(k)).map((k) => [x(k), y(probeByK.get(k)!.mean_reward)]);
  const p0 = task.calibration?.p0_mean ?? task.p0_mean;

  return (
    <div ref={wrap} className="w-full">
      <svg width={width} height={H} role="img" aria-label="k 阶梯：各前缀长度下的求解奖励" className="block">
        <defs>
          <pattern id="kl-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="8" className="stroke-faint" strokeWidth="1.5" opacity="0.35" />
          </pattern>
        </defs>

        {/* learnable band */}
        <rect
          x={M.left}
          y={y(BAND_HI)}
          width={plotW}
          height={y(BAND_LO) - y(BAND_HI)}
          className="fill-good"
          opacity="0.09"
        />
        <text x={M.left + plotW - 6} y={y(BAND_HI) + 14} textAnchor="end" className="fill-good text-[11px] font-medium">
          可学区间 {BAND_LO}–{BAND_HI}
        </text>

        {/* y grid */}
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line x1={M.left} x2={M.left + plotW} y1={y(v)} y2={y(v)} className="stroke-line" strokeOpacity="0.1" />
            <text x={M.left - 8} y={y(v) + 4} textAnchor="end" className="num fill-muted text-[11px]">
              {v.toFixed(2)}
            </text>
          </g>
        ))}
        <text x={12} y={M.top - 14} className="fill-muted text-[11px]">
          平均奖励
        </text>

        {/* columns */}
        {ks.map((k) => {
          const isStar = k === kStar;
          const isSel = k === selectedK;
          const can = startable.has(k);
          return (
            <g key={k}>
              {!can && <rect x={M.left + k * colW} y={M.top} width={colW} height={plotH} fill="url(#kl-hatch)" />}
              {(isSel || hoverK === k) && (
                <rect
                  x={M.left + k * colW + 1}
                  y={M.top}
                  width={colW - 2}
                  height={plotH}
                  className="fill-accent"
                  opacity={isSel ? 0.1 : 0.06}
                  rx="6"
                />
              )}
              {isStar && (
                <g>
                  <rect
                    x={M.left + k * colW + 2}
                    y={M.top - 24}
                    width={colW - 4}
                    height={18}
                    rx="9"
                    className="fill-good"
                  />
                  <text
                    x={x(k)}
                    y={M.top - 11}
                    textAnchor="middle"
                    className="fill-white text-[11px] font-semibold"
                    style={{ fill: 'white' }}
                  >
                    k* 起点
                  </text>
                  <line x1={x(k)} x2={x(k)} y1={M.top - 6} y2={M.top + plotH} className="stroke-good" strokeOpacity="0.5" strokeDasharray="3 3" />
                </g>
              )}
            </g>
          );
        })}

        {/* p0 reference */}
        {p0 !== null && p0 !== undefined && (
          <g>
            <line
              x1={M.left}
              x2={M.left + plotW}
              y1={y(p0)}
              y2={y(p0)}
              className="stroke-muted"
              strokeOpacity="0.55"
              strokeDasharray="5 4"
            />
            <text x={M.left + plotW - 6} y={y(p0) - 5} textAnchor="end" className="num fill-muted text-[11px]">
              p0（不给前缀）= {f2(p0)}
            </text>
          </g>
        )}

        {/* mean trajectory */}
        {means.length > 1 && (
          <polyline
            points={means.map((p) => p.join(',')).join(' ')}
            fill="none"
            className="stroke-accent"
            strokeWidth="2"
            strokeOpacity="0.55"
          />
        )}

        {/* probes */}
        {ks.map((k) => {
          const probe = probeByK.get(k);
          if (!probe) return null;
          const zone = zoneOf(probe.mean_reward)!;
          const color = ZONE_VAR[zone];
          const order = new Map<number, number>();
          return (
            <g key={k}>
              {probe.rewards.map((r, i) => {
                const seen = order.get(Math.round(r * 20)) ?? 0;
                order.set(Math.round(r * 20), seen + 1);
                const dx = ((seen % 2 === 0 ? 1 : -1) * Math.ceil(seen / 2) * 9);
                const dot = ZONE_VAR[zoneOf(r)!];
                return (
                  <circle
                    key={i}
                    cx={x(k) + Math.max(-colW / 2 + 8, Math.min(colW / 2 - 8, dx))}
                    cy={y(r)}
                    r="4.5"
                    style={{ fill: `rgb(${dot} / 0.85)`, stroke: 'rgb(var(--c-panel))', strokeWidth: 1.5 }}
                  >
                    <title>{`k=${k} · 第 ${i + 1} 次 · 奖励 ${r.toFixed(3)}`}</title>
                  </circle>
                );
              })}
              <line
                x1={x(k) - 15}
                x2={x(k) + 15}
                y1={y(probe.mean_reward)}
                y2={y(probe.mean_reward)}
                style={{ stroke: `rgb(${color})`, strokeWidth: 3.5, strokeLinecap: 'round' }}
              />
              <text
                x={x(k)}
                y={y(probe.mean_reward) - 11}
                textAnchor="middle"
                className="num fill-fg text-[11.5px] font-semibold"
              >
                {probe.mean_reward.toFixed(2)}
              </text>
            </g>
          );
        })}

        {/* x labels */}
        {ks.map((k) => {
          const title = k === 0 ? '不给前缀' : stepTitle.get(k) ?? `第 ${k} 步`;
          const clipped = title.length > maxChars ? `${title.slice(0, maxChars - 1)}…` : title;
          return (
            <g key={k}>
              <text
                x={x(k)}
                y={M.top + plotH + 20}
                textAnchor="middle"
                className={`num text-[12px] font-semibold ${k === kStar ? 'fill-good' : 'fill-fg'}`}
              >
                k={k}
              </text>
              <text x={x(k)} y={M.top + plotH + 36} textAnchor="middle" className="fill-muted text-[10.5px]">
                {clipped}
                <title>{k === 0 ? '不执行任何 oracle 步骤' : `已执行 oracle 第 1–${k} 步，最后一步：${title}`}</title>
              </text>
              {!startable.has(k) && (
                <text x={x(k)} y={M.top + plotH + 52} textAnchor="middle" className="fill-faint text-[10px]">
                  不可起跑
                </text>
              )}
            </g>
          );
        })}

        {/* hit areas */}
        {ks.map((k) => (
          <rect
            key={k}
            x={M.left + k * colW}
            y={M.top - 26}
            width={colW}
            height={plotH + 26 + 56}
            fill="transparent"
            style={{ cursor: probeByK.has(k) ? 'pointer' : 'default' }}
            onMouseEnter={() => setHoverK(k)}
            onMouseLeave={() => setHoverK(null)}
            onClick={() => probeByK.has(k) && onSelectK(k)}
          />
        ))}
      </svg>

      <div className="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1 px-1 text-xs text-muted">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-fg/60" />
          一次 rollout
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-[3px] w-4 rounded bg-fg/60" />
          该 k 的平均奖励
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="hatch h-3 w-4 rounded-sm border border-line/10" />
          不可作为起点（后缀校验未通过）
        </span>
        <span className="text-faint">点击某一列查看它的 rollout</span>
      </div>
    </div>
  );
}
