import { cpSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';

const root = dirname(
  createRequire(import.meta.url).resolve('@mediapipe/tasks-vision'),
);
cpSync(join(root, 'wasm'), 'public/wasm', { recursive: true });
