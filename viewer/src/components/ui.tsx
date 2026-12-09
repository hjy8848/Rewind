import type { ReactNode } from 'react';
import { ArrowDownRight, ArrowUpRight, Download, Loader2, Minus } from 'lucide-react';
import { ZONE_BG, ZONE_LABEL, zoneOf } from '../lib/format';

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(' ');
}

export function Panel({
  title,
  sub,
  actions,
  children,
  className,
  bodyClassName,
}: {
  title?: ReactNode;
  sub?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClassName?: string;
}) {
  return (
    <section className={cx('panel flex min-w-0 flex-col', className)}>
      {(title || actions) && (
        <header className="flex flex-wrap items-start justify-between gap-x-3 gap-y-2 px-4 pb-1 pt-3.5">
          <div className="min-w-[12rem] flex-1">
            {title && <h3 className="panel-title">{title}</h3>}
            {sub && <p className="panel-sub mt-0.5">{sub}</p>}
          </div>
          {actions && <div className="flex shrink-0 items-center gap-1.5">{actions}</div>}
        </header>
      )}
      <div className={cx('min-h-0 flex-1 px-4 pb-4 pt-2', bodyClassName)}>{children}</div>
    </section>
  );
}

export function ExportButton({ onClick, label = 'PNG' }: { onClick: () => void; label?: string }) {
  return (
    <button onClick={onClick} className="btn" title="导出为图片，可直接放进论文或幻灯片">
      <Download className="h-3.5 w-3.5" />
      {label}
    </button>
  );
}

export function Empty({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div
      className={cx(
        'flex flex-col items-center justify-center gap-1 px-6 py-10 text-center text-sm text-muted',
        className
      )}
    >
      {children}
    </div>
  );
}

export function Loading({ label = '加载中…' }: { label?: string }) {
  return (
    <div className="flex items-center justify-center gap-2 py-12 text-sm text-muted">
      <Loader2 className="h-4 w-4 animate-spin" />
      {label}
    </div>
  );
}

export function Stat({
  label,
  value,
  sub,
  tone,
  hint,
}: {
  label: string;
  value: ReactNode;
  sub?: ReactNode;
  tone?: 'good' | 'warn' | 'bad' | 'accent';
  hint?: string;
}) {
  const color =
    tone === 'good'
      ? 'text-good'
      : tone === 'warn'
        ? 'text-warn'
        : tone === 'bad'
          ? 'text-bad'
          : tone === 'accent'
            ? 'text-accent'
            : 'text-fg';
  return (
    <div className="panel min-w-0 px-4 py-3" title={hint}>
      <div className="eyebrow truncate">{label}</div>
      <div className={cx('num mt-1 truncate text-[22px] font-semibold leading-7', color)}>{value}</div>
      {sub && <div className="mt-0.5 truncate text-xs text-muted">{sub}</div>}
    </div>
  );
}

export function Badge({
  children,
  tone = 'neutral',
  className,
}: {
  children: ReactNode;
  tone?: 'neutral' | 'good' | 'warn' | 'bad' | 'accent' | 'violet' | 'info';
  className?: string;
}) {
  const tones = {
    neutral: 'border-line/10 bg-raised text-muted',
    good: 'border-good/30 bg-good/10 text-good',
    warn: 'border-warn/30 bg-warn/10 text-warn',
    bad: 'border-bad/30 bg-bad/10 text-bad',
    accent: 'border-accent/30 bg-accent/10 text-accent',
    violet: 'border-violet/30 bg-violet/10 text-violet',
    info: 'border-info/30 bg-info/10 text-info',
  };
  return (
    <span
      className={cx(
        'inline-flex items-center gap-1 whitespace-nowrap rounded-full border px-2 py-0.5 text-[11.5px] font-medium',
        tones[tone],
        className
      )}
    >
      {children}
    </span>
  );
}

export function ZoneBadge({ mean }: { mean: number | null | undefined }) {
  const z = zoneOf(mean);
  if (!z) return <Badge>未测</Badge>;
  return (
    <span
      className={cx(
        'inline-flex items-center rounded-full border px-2 py-0.5 text-[11.5px] font-medium',
        ZONE_BG[z]
      )}
    >
      {ZONE_LABEL[z]}
    </span>
  );
}

/** A signed change with an arrow. `goodWhen` says which direction is the desired one. */
export function Delta({
  value,
  digits = 2,
  goodWhen = 'up',
}: {
  value: number | null | undefined;
  digits?: number;
  goodWhen?: 'up' | 'down' | 'none';
}) {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return <span className="num text-faint">—</span>;
  }
  if (Math.abs(value) < 10 ** -(digits + 1)) {
    return (
      <span className="num inline-flex items-center gap-0.5 text-faint">
        <Minus className="h-3 w-3" />0
      </span>
    );
  }
  const up = value > 0;
  const good = goodWhen === 'none' ? null : goodWhen === 'up' ? up : !up;
  const color = good === null ? 'text-muted' : good ? 'text-good' : 'text-bad';
  const Icon = up ? ArrowUpRight : ArrowDownRight;
  return (
    <span className={cx('num inline-flex items-center gap-0.5 font-medium', color)}>
      <Icon className="h-3.5 w-3.5" />
      {up ? '+' : ''}
      {value.toFixed(digits)}
    </span>
  );
}

export function Segmented<T extends string>({
  value,
  options,
  onChange,
}: {
  value: T;
  options: { value: T; label: ReactNode }[];
  onChange: (v: T) => void;
}) {
  return (
    <div className="inline-flex rounded-md border border-line/10 bg-raised p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          onClick={() => onChange(o.value)}
          className={cx(
            'rounded px-2.5 py-1 text-xs font-medium transition-colors',
            value === o.value ? 'bg-panel text-fg shadow-sm' : 'text-muted hover:text-fg'
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Kbd({ children }: { children: ReactNode }) {
  return (
    <kbd className="rounded border border-line/15 bg-raised px-1.5 py-0.5 text-[11px] text-muted">
      {children}
    </kbd>
  );
}

/** Small colour legend explaining the three reward zones. Shown wherever a reward is coloured. */
export function ZoneLegend() {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted">
      <span className="inline-flex items-center gap-1.5">
        <span className="h-2.5 w-2.5 rounded-full bg-bad" />
        &lt; 0.25 太难
      </span>
      <span className="inline-flex items-center gap-1.5">
        <span className="h-2.5 w-2.5 rounded-full bg-good" />
        0.25–0.75 可学
      </span>
      <span className="inline-flex items-center gap-1.5">
        <span className="h-2.5 w-2.5 rounded-full bg-warn" />
        &gt; 0.75 太简单
      </span>
    </div>
  );
}
