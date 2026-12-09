import { useMemo, useState } from 'react';
import { ChevronsUpDown } from 'lucide-react';
import { diffLines, foldRows, type DiffRow } from '../lib/diff';
import { cx } from './ui';

const ROW = {
  same: '',
  add: 'bg-good/10',
  del: 'bg-bad/10',
};
const MARK = { same: ' ', add: '+', del: '−' };
const MARK_COLOR = { same: 'text-faint', add: 'text-good', del: 'text-bad' };

/** Side-by-side or unified line diff with unchanged stretches folded away. */
export function DiffView({
  original,
  modified,
  mode,
  originalLabel,
  modifiedLabel,
}: {
  original: string;
  modified: string;
  mode: 'split' | 'unified';
  originalLabel: string;
  modifiedLabel: string;
}) {
  const [expanded, setExpanded] = useState(false);
  const rows = useMemo(() => diffLines(original, modified), [original, modified]);
  const folded = useMemo(() => (expanded ? rows : foldRows(rows)), [rows, expanded]);
  const hasFold = folded.some((r) => 'fold' in r);
  const changed = rows.some((r) => r.kind !== 'same');

  if (!changed) {
    return (
      <div className="flex h-full items-center justify-center text-sm text-muted">
        这个文件在父题和子题之间没有变化。
      </div>
    );
  }

  return (
    <div className="scroll-thin h-full overflow-auto bg-panel text-[12.5px] leading-[20px]">
      {mode === 'split' && (
        <div className="sticky top-0 z-10 grid grid-cols-2 border-b border-line/10 bg-raised text-xs font-medium text-muted">
          <div className="border-r border-line/10 px-4 py-1.5">父题 · {originalLabel}</div>
          <div className="px-4 py-1.5">子题 · {modifiedLabel}</div>
        </div>
      )}
      <table className="w-full table-fixed border-collapse font-mono">
        <tbody>
          {folded.map((row, i) =>
            'fold' in row ? (
              <tr key={i}>
                <td colSpan={mode === 'split' ? 4 : 3} className="bg-raised/70 px-4 py-1 text-center text-xs text-faint">
                  <button className="inline-flex items-center gap-1 hover:text-fg" onClick={() => setExpanded(true)}>
                    <ChevronsUpDown className="h-3 w-3" />
                    {row.fold} 行未变化，点击展开
                  </button>
                </td>
              </tr>
            ) : mode === 'split' ? (
              <SplitRow key={i} row={row} />
            ) : (
              <UnifiedRow key={i} row={row} />
            )
          )}
        </tbody>
      </table>
      {hasFold === false && expanded && (
        <div className="px-4 py-2 text-center">
          <button className="text-xs text-muted hover:text-fg" onClick={() => setExpanded(false)}>
            重新折叠未变化的行
          </button>
        </div>
      )}
    </div>
  );
}

function SplitRow({ row }: { row: DiffRow }) {
  const leftTone = row.kind === 'del' ? ROW.del : '';
  const rightTone = row.kind === 'add' ? ROW.add : '';
  return (
    <tr>
      <td className={cx('w-12 select-none px-2 text-right align-top text-faint', leftTone)}>{row.leftNo ?? ''}</td>
      <td className={cx('whitespace-pre-wrap break-words border-r border-line/10 px-3 align-top', leftTone)}>
        {row.left ?? ''}
      </td>
      <td className={cx('w-12 select-none px-2 text-right align-top text-faint', rightTone)}>{row.rightNo ?? ''}</td>
      <td className={cx('whitespace-pre-wrap break-words px-3 align-top', rightTone)}>{row.right ?? ''}</td>
    </tr>
  );
}

function UnifiedRow({ row }: { row: DiffRow }) {
  const text = row.kind === 'add' ? row.right : row.left;
  return (
    <tr className={ROW[row.kind]}>
      <td className="w-12 select-none px-2 text-right align-top text-faint">{row.leftNo ?? ''}</td>
      <td className="w-12 select-none px-2 text-right align-top text-faint">{row.rightNo ?? ''}</td>
      <td className="whitespace-pre-wrap break-words px-3 align-top">
        <span className={cx('mr-2 select-none', MARK_COLOR[row.kind])}>{MARK[row.kind]}</span>
        {text}
      </td>
    </tr>
  );
}
