import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/api': process.env.API_TARGET ?? 'http://127.0.0.1:3000' },
    fs: {
      deny: [
        '**/data/**',
        '**/.venv/**',
        '**/.env*',
        '**/*.{pem,crt,pt,task,npz,mp4}',
        '**/.git/**',
      ],
    },
  },
  test: {
    include: ['src/**/*.test.{ts,tsx}'],
    environment: 'jsdom',
  },
});
