import { useEffect, useMemo, useRef, useState } from 'react';
import Editor, { type OnMount } from '@monaco-editor/react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  Check,
  Code2,
  Copy,
  Database,
  FileCode,
  FileText,
  FlaskConical,
  Layers,
  Search,
  Sparkles,
  Table2,
  WrapText,
} from 'lucide-react';
import { api } from '../api';
import { configureMonacoTheme } from '../lib/monaco';
import type { TaskDetail, TaskFileEntry, TaskFilePayload } from '../types';

interface Props {
  runId: string;
  task: TaskDetail;
}

const CATEGORY_META: Record<
  TaskFileEntry['category'],
  { label: string; icon: typeof FileText; accent: string }
> = {
  instruction: { label: 'Instruction', icon: FileText, accent: 'text-indigo-400' },
  data: { label: 'Input Data', icon: Database, accent: 'text-emerald-400' },
  oracle: { label: 'Oracle Solution', icon: Sparkles, accent: 'text-amber-400' },
  tests: { label: 'Tests', icon: FlaskConical, accent: 'text-sky-400' },
  environment: { label: 'Environment', icon: Layers, accent: 'text-zinc-400' },
  other: { label: 'Other', icon: FileCode, accent: 'text-zinc-500' },
};

export function TaskExplorerView({ runId, task }: Props) {
  const [selectedPath, setSelectedPath] = useState<string>('');
  const [file, setFile] = useState<TaskFilePayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [rawMode, setRawMode] = useState(false);
  const [wordWrap, setWordWrap] = useState(true);
  const [copied, setCopied] = useState(false);
  const [csvQuery, setCsvQuery] = useState('');
  const editorRef = useRef<Parameters<OnMount>[0] | null>(null);

  useEffect(() => {
    const preferred =
      task.files.find((f) => f.path === 'instruction.md')?.path ?? task.files[0]?.path ?? '';
    setSelectedPath(preferred);
    setRawMode(false);
    setCsvQuery('');
  }, [task.task_id, task.files]);

  useEffect(() => {
    if (!selectedPath) {
      setFile(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    api
      .getTaskFile(runId, task.task_id, selectedPath)
      .then((payload) => {
        if (!cancelled) {
          setFile(payload);
          setRawMode(false);
          setCsvQuery('');
        }
      })
      .catch(() => {
        if (!cancelled) setFile(null);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [runId, task.task_id, selectedPath]);

  const groupedFiles = useMemo(() => {
    const groups = new Map<TaskFileEntry['category'], TaskFileEntry[]>();
    for (const f of task.files) {
      const list = groups.get(f.category) ?? [];
      list.push(f);
      groups.set(f.category, list);
    }
    return Array.from(groups.entries());
  }, [task.files]);

  const filteredCsvRows = useMemo(() => {
    if (!file?.csv_preview) return [];
    const q = csvQuery.trim().toLowerCase();
    if (!q) return file.csv_preview.rows;
    return file.csv_preview.rows.filter((row) =>
      row.some((cell) => cell.toLowerCase().includes(q))
    );
  }, [file, csvQuery]);

  const handleCopy = async () => {
    if (!file) return;
    await navigator.clipboard.writeText(file.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const jumpToLine = (line: number) => {
    const ed = editorRef.current;
    if (!ed) return;
    ed.revealLineInCenter(line);
    ed.setPosition({ lineNumber: line, column: 1 });
    ed.focus();
  };

  const isSolveSh = selectedPath.endsWith('solve.sh');

  return (
    <div className="flex h-full min-h-0">
      {/* File Tree */}
      <aside className="w-60 shrink-0 border-r border-white/[0.07] bg-[#0c0d11] overflow-y-auto p-3">
        <div className="mb-2.5 flex items-center justify-between px-1.5">
          <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
            Task Files
          </span>
          <span className="font-mono text-[11px] text-zinc-600 tabular-nums">
            {task.files.length}
          </span>
        </div>

        {groupedFiles.length === 0 ? (
          <div className="px-2 py-6 text-xs text-zinc-500">No task files found on disk.</div>
        ) : (
          <div className="space-y-4">
            {groupedFiles.map(([category, items]) => {
              const meta = CATEGORY_META[category];
              const Icon = meta.icon;
              return (
                <div key={category}>
                  <div className="mb-1 flex items-center gap-1.5 px-1.5 text-[11px] font-medium text-zinc-500">
                    <Icon className={`h-3 w-3 ${meta.accent}`} />
                    <span>{meta.label}</span>
                  </div>
                  <div className="space-y-0.5">
                    {items.map((item) => {
                      const active = item.path === selectedPath;
                      return (
                        <button
                          key={item.path}
                          onClick={() => setSelectedPath(item.path)}
                          className={`group flex w-full items-center justify-between rounded-md px-2 py-1.5 text-left text-[12.5px] transition-colors ${
                            active
                              ? 'bg-white/[0.08] text-zinc-100'
                              : 'text-zinc-400 hover:bg-white/[0.04] hover:text-zinc-200'
                          }`}
                        >
                          <span className="truncate font-mono text-[12px]">{item.name}</span>
                          <span className="ml-2 shrink-0 font-mono text-[10px] text-zinc-600 tabular-nums">
                            {item.size_bytes < 1024
                              ? `${item.size_bytes}B`
                              : `${(item.size_bytes / 1024).toFixed(1)}K`}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </aside>

      {/* Main File Content Viewer */}
      <section className="flex flex-1 flex-col min-w-0 bg-[#0d0e12]">
        {/* Toolbar */}
        <div className="flex h-10 shrink-0 items-center justify-between border-b border-white/[0.07] px-4">
          <div className="flex items-center gap-2 min-w-0">
            <span className="truncate font-mono text-[12.5px] text-zinc-200">
              {selectedPath || 'Select a file'}
            </span>
            {file && (
              <span className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
                {file.viewer_kind === 'csv'
                  ? `CSV · ${file.csv_preview?.total_rows ?? 0} rows`
                  : file.language}
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            {file && (file.viewer_kind === 'markdown' || file.viewer_kind === 'csv') && (
              <button
                onClick={() => setRawMode((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-md border border-white/[0.08] bg-white/[0.03] px-2.5 py-1 text-[11.5px] text-zinc-300 hover:bg-white/[0.07] transition-colors"
              >
                {rawMode ? (
                  <>
                    {file.viewer_kind === 'csv' ? (
                      <Table2 className="h-3.5 w-3.5 text-emerald-400" />
                    ) : (
                      <FileText className="h-3.5 w-3.5 text-indigo-400" />
                    )}
                    <span>{file.viewer_kind === 'csv' ? 'Table' : 'Rendered'}</span>
                  </>
                ) : (
                  <>
                    <Code2 className="h-3.5 w-3.5 text-zinc-400" />
                    <span>Raw</span>
                  </>
                )}
              </button>
            )}

            {(rawMode || (file && file.viewer_kind !== 'markdown' && file.viewer_kind !== 'csv')) && (
              <button
                onClick={() => setWordWrap((v) => !v)}
                title="Toggle word wrap"
                className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11.5px] transition-colors ${
                  wordWrap
                    ? 'border-indigo-500/40 bg-indigo-500/10 text-indigo-300'
                    : 'border-white/[0.08] bg-white/[0.03] text-zinc-400 hover:text-zinc-200'
                }`}
              >
                <WrapText className="h-3.5 w-3.5" />
              </button>
            )}

            <button
              onClick={handleCopy}
              disabled={!file}
              className="inline-flex items-center gap-1.5 rounded-md border border-white/[0.08] bg-white/[0.03] px-2.5 py-1 text-[11.5px] text-zinc-300 hover:bg-white/[0.07] disabled:opacity-40 transition-colors"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-400" />
                  <span className="text-emerald-300">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5 text-zinc-400" />
                  <span>Copy</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Oracle STEP milestones bar for solve.sh */}
        {isSolveSh && task.oracle_steps.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5 border-b border-white/[0.07] bg-[#101117] px-4 py-2">
            <span className="mr-1 text-[11px] font-medium text-zinc-500">Oracle milestones:</span>
            {task.oracle_steps.map((step) => (
              <button
                key={step.index}
                onClick={() => jumpToLine(step.line)}
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] transition-colors ${
                  step.startable
                    ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20'
                    : 'border-white/[0.08] bg-white/[0.03] text-zinc-400 hover:bg-white/[0.08]'
                }`}
                title={`${step.title} (line ${step.line})`}
              >
                <span className="font-mono font-medium">STEP {step.index}</span>
                <span className="max-w-[140px] truncate text-zinc-400">{step.title}</span>
              </button>
            ))}
          </div>
        )}

        {/* Content Body */}
        <div className="flex-1 min-h-0 overflow-hidden">
          {loading ? (
            <div className="flex h-full items-center justify-center text-xs text-zinc-500">
              Loading file...
            </div>
          ) : !file ? (
            <div className="flex h-full items-center justify-center text-xs text-zinc-500">
              Select a file from the task tree to inspect its contents.
            </div>
          ) : file.viewer_kind === 'markdown' && !rawMode ? (
            <div className="h-full overflow-y-auto px-8 py-6">
              <div className="rewind-prose mx-auto max-w-3xl">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{file.content}</ReactMarkdown>
              </div>
            </div>
          ) : file.viewer_kind === 'csv' && file.csv_preview && !rawMode ? (
            <div className="flex h-full flex-col">
              <div className="flex items-center justify-between border-b border-white/[0.06] px-4 py-2">
                <div className="relative w-64">
                  <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-zinc-500" />
                  <input
                    value={csvQuery}
                    onChange={(e) => setCsvQuery(e.target.value)}
                    placeholder="Filter table rows..."
                    className="w-full rounded-md border border-white/[0.08] bg-[#09090b] py-1 pl-8 pr-3 text-xs text-zinc-200 placeholder:text-zinc-600 focus:border-indigo-500/50 focus:outline-none"
                  />
                </div>
                <span className="font-mono text-[11px] text-zinc-500 tabular-nums">
                  {filteredCsvRows.length} / {file.csv_preview.total_rows} rows ·{' '}
                  {file.csv_preview.headers.length} cols
                </span>
              </div>
              <div className="flex-1 overflow-auto">
                <table className="w-full border-collapse text-left text-[12px]">
                  <thead className="sticky top-0 z-10 bg-[#13141a]">
                    <tr>
                      <th className="border-b border-r border-white/[0.07] px-3 py-2 font-mono text-[10.5px] font-medium text-zinc-500">
                        #
                      </th>
                      {file.csv_preview.headers.map((h, i) => (
                        <th
                          key={i}
                          className="border-b border-r border-white/[0.07] px-3 py-2 font-mono text-[11px] font-medium text-zinc-300"
                        >
                          {h}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {filteredCsvRows.map((row, rIdx) => (
                      <tr
                        key={rIdx}
                        className="border-b border-white/[0.05] hover:bg-white/[0.03] transition-colors"
                      >
                        <td className="border-r border-white/[0.05] px-3 py-1.5 font-mono text-[11px] text-zinc-600 tabular-nums">
                          {rIdx + 1}
                        </td>
                        {row.map((cell, cIdx) => (
                          <td
                            key={cIdx}
                            className="border-r border-white/[0.05] px-3 py-1.5 font-mono text-[12px] text-zinc-200 whitespace-nowrap"
                          >
                            {cell || <span className="text-zinc-600">—</span>}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <Editor
              height="100%"
              language={file.language}
              value={file.content}
              theme="rewind-dark"
              beforeMount={configureMonacoTheme}
              onMount={(ed) => {
                editorRef.current = ed;
              }}
              options={{
                readOnly: true,
                minimap: { enabled: false },
                fontSize: 12.5,
                lineHeight: 20,
                fontFamily: '"JetBrains Mono", ui-monospace, monospace',
                wordWrap: wordWrap ? 'on' : 'off',
                scrollBeyondLastLine: false,
                renderLineHighlight: 'line',
                padding: { top: 12, bottom: 16 },
              }}
            />
          )}
        </div>
      </section>
    </div>
  );
}
