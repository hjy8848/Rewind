import { useEffect, useMemo, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Check, Code2, Copy, Database, FileCode, FileText, FlaskConical, Layers, Search, Sparkles, Table2, WrapText } from 'lucide-react';
import { api } from '../api';
import type { TaskDetail, TaskFileEntry, TaskFilePayload } from '../types';
import { bytes } from '../lib/format';
import { CodeView, type CodeViewHandle } from './CodeView';
import { Empty, Loading, cx } from './ui';

const CATEGORY: Record<TaskFileEntry['category'], { label: string; icon: typeof FileText; tone: string }> = {
  instruction: { label: '题面', icon: FileText, tone: 'text-accent' },
  data: { label: '输入数据', icon: Database, tone: 'text-good' },
  oracle: { label: 'Oracle 解答', icon: Sparkles, tone: 'text-warn' },
  tests: { label: '测试', icon: FlaskConical, tone: 'text-info' },
  environment: { label: '环境', icon: Layers, tone: 'text-muted' },
  other: { label: '其他', icon: FileCode, tone: 'text-faint' },
};

export function FilesView({ runId, task }: { runId: string; task: TaskDetail }) {
  const [path, setPath] = useState('');
  const [file, setFile] = useState<TaskFilePayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [raw, setRaw] = useState(false);
  const [wrap, setWrap] = useState(true);
  const [copied, setCopied] = useState(false);
  const [csvQuery, setCsvQuery] = useState('');
  const [markedLine, setMarkedLine] = useState<number | null>(null);
  const code = useRef<CodeViewHandle | null>(null);

  useEffect(() => {
    setPath(task.files.find((f) => f.path === 'instruction.md')?.path ?? task.files[0]?.path ?? '');
  }, [task.task_id, task.files]);

  useEffect(() => {
    if (!path) {
      setFile(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    setRaw(false);
    setCsvQuery('');
    setMarkedLine(null);
    api
      .getTaskFile(runId, task.task_id, path)
      .then((p) => !cancelled && setFile(p))
      .catch((e: Error) => {
        if (!cancelled) {
          setFile(null);
          setError(e.message);
        }
      })
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [runId, task.task_id, path]);

  const groups = useMemo(() => {
    const map = new Map<TaskFileEntry['category'], TaskFileEntry[]>();
    task.files.forEach((f) => map.set(f.category, [...(map.get(f.category) ?? []), f]));
    return [...map.entries()];
  }, [task.files]);

  const rows = useMemo(() => {
    if (!file?.csv_preview) return [];
    const q = csvQuery.trim().toLowerCase();
    return q ? file.csv_preview.rows.filter((r) => r.some((c) => c.toLowerCase().includes(q))) : file.csv_preview.rows;
  }, [file, csvQuery]);

  const copy = async () => {
    if (!file) return;
    await navigator.clipboard.writeText(file.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1400);
  };

  const showCode = file && !(file.viewer_kind === 'markdown' && !raw) && !(file.viewer_kind === 'csv' && file.csv_preview && !raw);
  const isSolve = path.endsWith('solve.sh');

  return (
    <div className="flex h-full min-h-0">
      <aside className="scroll-thin w-64 shrink-0 overflow-y-auto border-r border-line/10 bg-panel p-3">
        <div className="eyebrow mb-3 px-1.5">题目文件 · {task.files.length}</div>
        {groups.length === 0 ? (
          <div className="px-2 py-6 text-sm text-muted">磁盘上找不到这道题的目录。</div>
        ) : (
          <div className="space-y-4">
            {groups.map(([cat, items]) => {
              const meta = CATEGORY[cat];
              const Icon = meta.icon;
              return (
                <div key={cat}>
                  <div className="mb-1 flex items-center gap-1.5 px-1.5 text-xs font-medium text-muted">
                    <Icon className={cx('h-3.5 w-3.5', meta.tone)} />
                    {meta.label}
                  </div>
                  {items.map((f) => (
                    <button
                      key={f.path}
                      onClick={() => setPath(f.path)}
                      title={f.path}
                      className={cx(
                        'flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left text-[13px] transition-colors',
                        f.path === path ? 'bg-accent/10 text-fg' : 'text-muted hover:bg-line/[0.05] hover:text-fg'
                      )}
                    >
                      <span className="num truncate">{f.path}</span>
                      <span className="num shrink-0 text-[10.5px] text-faint">{bytes(f.size_bytes)}</span>
                    </button>
                  ))}
                </div>
              );
            })}
          </div>
        )}
      </aside>

      <section className="flex min-w-0 flex-1 flex-col bg-panel">
        <div className="flex h-11 shrink-0 items-center justify-between gap-3 border-b border-line/10 px-4">
          <div className="flex min-w-0 items-center gap-2">
            <span className="num truncate text-sm font-medium">{path || '选择一个文件'}</span>
            {file && (
              <span className="rounded bg-raised px-1.5 py-0.5 text-[11px] text-muted">
                {file.viewer_kind === 'csv' ? `CSV · ${file.csv_preview?.total_rows ?? 0} 行` : file.language}
                {file.truncated && ' · 已截断'}
              </span>
            )}
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            {file && (file.viewer_kind === 'markdown' || file.viewer_kind === 'csv') && (
              <button className="btn" onClick={() => setRaw((v) => !v)}>
                {raw ? (file.viewer_kind === 'csv' ? <Table2 className="h-3.5 w-3.5" /> : <FileText className="h-3.5 w-3.5" />) : <Code2 className="h-3.5 w-3.5" />}
                {raw ? (file.viewer_kind === 'csv' ? '表格' : '渲染') : '源码'}
              </button>
            )}
            {showCode && (
              <button className={cx('btn', wrap && 'btn-on')} onClick={() => setWrap((v) => !v)} title="自动换行">
                <WrapText className="h-3.5 w-3.5" />
              </button>
            )}
            <button className="btn" onClick={copy} disabled={!file}>
              {copied ? <Check className="h-3.5 w-3.5 text-good" /> : <Copy className="h-3.5 w-3.5" />}
              {copied ? '已复制' : '复制'}
            </button>
          </div>
        </div>

        {isSolve && task.oracle_steps.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5 border-b border-line/10 bg-raised/50 px-4 py-2">
            <span className="mr-1 text-xs font-medium text-muted">Oracle 步骤</span>
            {task.oracle_steps.map((s) => (
              <button
                key={s.index}
                onClick={() => {
                  setMarkedLine(s.line);
                  code.current?.scrollToLine(s.line);
                }}
                title={`${s.title}（第 ${s.line} 行）${s.startable ? ' · 可作为起点' : ' · 不可作为起点'}`}
                className={cx(
                  'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs transition-colors',
                  s.startable
                    ? 'border-good/30 bg-good/10 text-good hover:bg-good/20'
                    : 'border-line/10 bg-panel text-muted hover:text-fg'
                )}
              >
                <b className="num">{s.index}</b>
                <span className="max-w-[160px] truncate">{s.title}</span>
                {s.starts_daemon && <span title="启动后台服务" className="text-warn">⚙</span>}
              </button>
            ))}
            <span className="ml-1 text-xs text-faint">绿色 = 通过后缀校验，可作为起点</span>
          </div>
        )}

        <div className="min-h-0 flex-1 overflow-hidden">
          {loading ? (
            <Loading label="读取文件…" />
          ) : error ? (
            <Empty>
              <span className="text-bad">读取失败</span>
              <span className="text-xs">{error}</span>
            </Empty>
          ) : !file ? (
            <Empty>从左侧选择一个文件。</Empty>
          ) : file.viewer_kind === 'markdown' && !raw ? (
            <div className="scroll-thin h-full overflow-y-auto px-8 py-6">
              <div className="prose-rewind mx-auto max-w-3xl">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{file.content}</ReactMarkdown>
              </div>
            </div>
          ) : file.viewer_kind === 'csv' && file.csv_preview && !raw ? (
            <div className="flex h-full flex-col">
              <div className="flex items-center justify-between border-b border-line/10 px-4 py-2">
                <div className="relative w-64">
                  <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-faint" />
                  <input
                    value={csvQuery}
                    onChange={(e) => setCsvQuery(e.target.value)}
                    placeholder="筛选行…"
                    className="w-full rounded-md border border-line/10 bg-panel py-1 pl-8 pr-3 text-xs placeholder:text-faint focus:border-accent/50 focus:outline-none"
                  />
                </div>
                <span className="num text-xs text-muted">
                  {rows.length} / {file.csv_preview.total_rows} 行 · {file.csv_preview.headers.length} 列
                </span>
              </div>
              <div className="scroll-thin flex-1 overflow-auto">
                <table className="w-full border-collapse text-left text-[13px]">
                  <thead className="sticky top-0 z-10 bg-raised">
                    <tr>
                      <th className="border-b border-r border-line/10 px-3 py-2 text-xs font-medium text-faint">#</th>
                      {file.csv_preview.headers.map((h, i) => (
                        <th key={i} className="num border-b border-r border-line/10 px-3 py-2 text-xs font-semibold">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r, i) => (
                      <tr key={i} className="border-b border-line/[0.06] hover:bg-line/[0.04]">
                        <td className="num border-r border-line/[0.06] px-3 py-1.5 text-xs text-faint">{i + 1}</td>
                        {r.map((c, j) => (
                          <td key={j} className="num whitespace-nowrap border-r border-line/[0.06] px-3 py-1.5">{c || <span className="text-faint">—</span>}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <CodeView ref={code} code={file.content} language={file.language} wrap={wrap} highlightLine={markedLine} />
          )}
        </div>
      </section>
    </div>
  );
}
