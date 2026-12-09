import { forwardRef, useImperativeHandle, useMemo, useRef } from 'react';
import hljs from 'highlight.js/lib/core';
import bash from 'highlight.js/lib/languages/bash';
import css from 'highlight.js/lib/languages/css';
import dockerfile from 'highlight.js/lib/languages/dockerfile';
import ini from 'highlight.js/lib/languages/ini';
import javascript from 'highlight.js/lib/languages/javascript';
import json from 'highlight.js/lib/languages/json';
import markdown from 'highlight.js/lib/languages/markdown';
import python from 'highlight.js/lib/languages/python';
import sql from 'highlight.js/lib/languages/sql';
import typescript from 'highlight.js/lib/languages/typescript';
import xml from 'highlight.js/lib/languages/xml';
import yaml from 'highlight.js/lib/languages/yaml';

hljs.registerLanguage('bash', bash);
hljs.registerLanguage('shell', bash);
hljs.registerLanguage('css', css);
hljs.registerLanguage('dockerfile', dockerfile);
hljs.registerLanguage('ini', ini);
hljs.registerLanguage('javascript', javascript);
hljs.registerLanguage('json', json);
hljs.registerLanguage('markdown', markdown);
hljs.registerLanguage('python', python);
hljs.registerLanguage('sql', sql);
hljs.registerLanguage('typescript', typescript);
hljs.registerLanguage('html', xml);
hljs.registerLanguage('xml', xml);
hljs.registerLanguage('yaml', yaml);

export function highlightLines(code: string, language: string): string[] {
  const lines = code.split('\n');
  if (!hljs.getLanguage(language) || code.length > 300_000) return lines.map(escapeHtml);
  // Highlight whole file so multi-line constructs stay correct, then split on newlines while
  // re-opening any spans that cross a line boundary.
  const html = hljs.highlight(code, { language, ignoreIllegals: true }).value;
  const out: string[] = [];
  let open: string[] = [];
  for (const raw of html.split('\n')) {
    const line = open.join('') + raw;
    const stack = [...open];
    const re = /<span[^>]*>|<\/span>/g;
    let m: RegExpExecArray | null;
    while ((m = re.exec(raw))) {
      if (m[0] === '</span>') stack.pop();
      else stack.push(m[0]);
    }
    out.push(line + '</span>'.repeat(stack.length));
    open = stack;
  }
  return out;
}

function escapeHtml(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

export interface CodeViewHandle {
  scrollToLine: (line: number) => void;
}

/** Read-only code viewer: line numbers, offline syntax highlighting, wrap toggle, jump-to-line. */
export const CodeView = forwardRef<
  CodeViewHandle,
  { code: string; language: string; wrap?: boolean; highlightLine?: number | null }
>(function CodeView({ code, language, wrap = true, highlightLine }, ref) {
  const lines = useMemo(() => highlightLines(code, language), [code, language]);
  const box = useRef<HTMLDivElement | null>(null);

  useImperativeHandle(ref, () => ({
    scrollToLine(line: number) {
      const el = box.current?.querySelector<HTMLElement>(`[data-line="${line}"]`);
      el?.scrollIntoView({ block: 'center', behavior: 'smooth' });
    },
  }));

  const width = String(lines.length).length;
  return (
    <div ref={box} className="hljs-wrap scroll-thin h-full overflow-auto bg-panel py-3 text-[12.5px] leading-[20px]">
      <table className="w-full border-collapse font-mono">
        <tbody>
          {lines.map((html, i) => (
            <tr
              key={i}
              data-line={i + 1}
              className={highlightLine === i + 1 ? 'bg-accent/10' : 'hover:bg-line/[0.04]'}
            >
              <td
                className="select-none border-r border-line/10 px-3 text-right align-top text-faint"
                style={{ minWidth: `${width + 3}ch` }}
              >
                {i + 1}
              </td>
              <td
                className={`px-4 align-top ${wrap ? 'whitespace-pre-wrap break-words' : 'whitespace-pre'}`}
                dangerouslySetInnerHTML={{ __html: html || ' ' }}
              />
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
});
