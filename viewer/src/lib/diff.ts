export type DiffRowKind = 'same' | 'add' | 'del';

export interface DiffRow {
  kind: DiffRowKind;
  left: string | null;
  right: string | null;
  leftNo: number | null;
  rightNo: number | null;
}

/** Line diff with common prefix/suffix trimming, then an LCS table on what is left. Task files are
 *  small, so this stays fast; very large inputs fall back to a whole-block replace. */
export function diffLines(original: string, modified: string): DiffRow[] {
  const a = original.split('\n');
  const b = modified.split('\n');

  let start = 0;
  while (start < a.length && start < b.length && a[start] === b[start]) start++;
  let endA = a.length;
  let endB = b.length;
  while (endA > start && endB > start && a[endA - 1] === b[endB - 1]) {
    endA--;
    endB--;
  }

  const rows: DiffRow[] = [];
  let ln = 1;
  let rn = 1;
  const push = (kind: DiffRowKind, left: string | null, right: string | null) => {
    rows.push({
      kind,
      left,
      right,
      leftNo: left === null ? null : ln,
      rightNo: right === null ? null : rn,
    });
    if (left !== null) ln++;
    if (right !== null) rn++;
  };

  for (let i = 0; i < start; i++) push('same', a[i], b[i]);

  const midA = a.slice(start, endA);
  const midB = b.slice(start, endB);
  const cells = midA.length * midB.length;

  if (cells > 4_000_000) {
    midA.forEach((l) => push('del', l, null));
    midB.forEach((l) => push('add', null, l));
  } else {
    const n = midA.length;
    const m = midB.length;
    const table: Uint32Array[] = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1));
    for (let i = n - 1; i >= 0; i--) {
      for (let j = m - 1; j >= 0; j--) {
        table[i][j] =
          midA[i] === midB[j] ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1]);
      }
    }
    let i = 0;
    let j = 0;
    while (i < n && j < m) {
      if (midA[i] === midB[j]) {
        push('same', midA[i], midB[j]);
        i++;
        j++;
      } else if (table[i + 1][j] >= table[i][j + 1]) {
        push('del', midA[i], null);
        i++;
      } else {
        push('add', null, midB[j]);
        j++;
      }
    }
    while (i < n) push('del', midA[i++], null);
    while (j < m) push('add', null, midB[j++]);
  }

  for (let i = endA; i < a.length; i++) push('same', a[i], b[i - endA + endB]);
  return rows;
}

/** Collapse long runs of unchanged lines to a marker, keeping `context` lines around changes. */
export function foldRows(rows: DiffRow[], context = 3): (DiffRow | { fold: number })[] {
  const keep = new Array(rows.length).fill(false);
  rows.forEach((row, i) => {
    if (row.kind !== 'same') {
      for (let k = Math.max(0, i - context); k <= Math.min(rows.length - 1, i + context); k++) {
        keep[k] = true;
      }
    }
  });
  if (!keep.some(Boolean)) return rows.length > 12 ? [{ fold: rows.length }] : rows;
  const out: (DiffRow | { fold: number })[] = [];
  let hidden = 0;
  rows.forEach((row, i) => {
    if (keep[i]) {
      if (hidden) {
        out.push({ fold: hidden });
        hidden = 0;
      }
      out.push(row);
    } else {
      hidden++;
    }
  });
  if (hidden) out.push({ fold: hidden });
  return out;
}
