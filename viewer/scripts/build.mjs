import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'vite';
import react from '@vitejs/plugin-react';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

await build({
  root,
  configFile: false,
  plugins: [react()],
  build: {
    outDir: path.resolve(root, '../autoenvscaling/rewind/viewer/static'),
    emptyOutDir: true,
    sourcemap: false,
  },
});
