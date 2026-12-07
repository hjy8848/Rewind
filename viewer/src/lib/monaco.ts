import type { Monaco } from '@monaco-editor/react';

let defined = false;

export function configureMonacoTheme(monaco: Monaco): void {
  if (defined) return;
  defined = true;
  monaco.editor.defineTheme('rewind-dark', {
    base: 'vs-dark',
    inherit: true,
    rules: [
      { token: 'comment', foreground: '6b7280', fontStyle: 'italic' },
      { token: 'keyword', foreground: 'a78bfa' },
      { token: 'string', foreground: '6ee7b7' },
      { token: 'number', foreground: 'fbbf24' },
      { token: 'type', foreground: '93c5fd' },
    ],
    colors: {
      'editor.background': '#0d0e12',
      'editor.foreground': '#e4e4e7',
      'editor.lineHighlightBackground': '#181920',
      'editorLineNumber.foreground': '#52525b',
      'editorLineNumber.activeForeground': '#a1a1aa',
      'editor.selectionBackground': '#6366f140',
      'editorGutter.background': '#0d0e12',
      'diffEditor.insertedTextBackground': '#10b98122',
      'diffEditor.removedTextBackground': '#f43f5e24',
      'diffEditor.insertedLineBackground': '#10b98114',
      'diffEditor.removedLineBackground': '#f43f5e16',
    },
  });
}
