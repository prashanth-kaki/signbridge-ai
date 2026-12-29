import { defineConfig } from '@playwright/test';
export default defineConfig({
  testDir: './e2e',
  timeout: 120000,
  expect: { timeout: 30000 },
  use: {
    baseURL: process.env.P4_URL ?? 'http://localhost:5173',
    launchOptions: {
      args: [
        '--use-fake-device-for-media-stream',
        '--use-fake-ui-for-media-stream',
        '--enable-unsafe-swiftshader',
        ...(process.env.P4_CAMERA
          ? ['--use-file-for-fake-video-capture=' + process.env.P4_CAMERA]
          : []),
      ],
    },
  },
});
