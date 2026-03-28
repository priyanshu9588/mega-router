import { defineConfig } from 'tsup';

export default defineConfig([
  // Main package bundle
  {
    entry: { index: 'src/index.ts' },
    format: ['esm', 'cjs'],
    dts: true,
    splitting: false,
    sourcemap: true,
    clean: true,
    treeshake: true,
    minify: false,
    target: 'es2022',
    // @huggingface/transformers is a peer/optional dependency — never bundle it
    external: ['@huggingface/transformers'],
  },
  // Worker thread bundle — separate standalone file, no dts needed
  {
    entry: { worker: 'src/ml/worker.ts' },
    format: ['esm', 'cjs'],
    dts: false,
    splitting: false,
    sourcemap: true,
    clean: false, // don't wipe index build
    treeshake: true,
    minify: false,
    target: 'es2022',
    external: ['@huggingface/transformers'],
  },
]);
