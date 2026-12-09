/** The calibration band: a start state is learnable when the solver's mean reward is inside it. */
export const BAND_LO = 0.25;
export const BAND_HI = 0.75;

export type Zone = 'hard' | 'band' | 'easy';

export function zoneOf(mean: number | null | undefined): Zone | null {
  if (mean === null || mean === undefined) return null;
  if (mean < BAND_LO) return 'hard';
  if (mean > BAND_HI) return 'easy';
  return 'band';
}

export const ZONE_LABEL: Record<Zone, string> = {
  hard: '太难（低于区间）',
  band: '在区间内（可学）',
  easy: '太简单（高于区间）',
};

/** Tailwind text/bg/border classes per zone. Same colours everywhere a reward is shown. */
export const ZONE_TEXT: Record<Zone, string> = {
  hard: 'text-bad',
  band: 'text-good',
  easy: 'text-warn',
};
export const ZONE_BG: Record<Zone, string> = {
  hard: 'bg-bad/10 border-bad/30 text-bad',
  band: 'bg-good/10 border-good/30 text-good',
  easy: 'bg-warn/10 border-warn/30 text-warn',
};
export const ZONE_VAR: Record<Zone, string> = {
  hard: 'var(--c-bad)',
  band: 'var(--c-good)',
  easy: 'var(--c-warn)',
};

export function rewardClass(reward: number | null | undefined): string {
  const z = zoneOf(reward);
  return z ? ZONE_TEXT[z] : 'text-faint';
}

export function f2(v: number | null | undefined): string {
  return v === null || v === undefined ? '—' : v.toFixed(2);
}
export function f3(v: number | null | undefined): string {
  return v === null || v === undefined ? '—' : v.toFixed(3);
}
export function signed(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined) return '—';
  return `${v >= 0 ? '+' : ''}${v.toFixed(digits)}`;
}
export function pct(v: number | null | undefined): string {
  return v === null || v === undefined ? '—' : `${(v * 100).toFixed(0)}%`;
}

export function mean(values: (number | null | undefined)[]): number | null {
  const xs = values.filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
}

export function std(values: number[]): number {
  if (values.length < 2) return 0;
  const m = values.reduce((a, b) => a + b, 0) / values.length;
  return Math.sqrt(values.reduce((a, b) => a + (b - m) ** 2, 0) / values.length);
}

export function bytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

export function duration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return '—';
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const m = Math.floor(seconds / 60);
  return `${m}m ${Math.round(seconds - m * 60)}s`;
}

/** Task score used for sorting and deltas: the latest training mean, else the k=0 mean. */
export function scoreOf(t: { latest_mean: number | null; p0_mean: number | null }): number | null {
  return t.latest_mean ?? t.p0_mean;
}

export function downloadText(filename: string, text: string, mime = 'text/csv'): void {
  const blob = new Blob([text], { type: `${mime};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function toCsv(rows: (string | number | null)[][]): string {
  const esc = (v: string | number | null) => {
    const s = v === null ? '' : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return rows.map((r) => r.map(esc).join(',')).join('\n');
}
