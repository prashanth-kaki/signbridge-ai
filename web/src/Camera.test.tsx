import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { vi, expect, it, afterEach } from 'vitest';
import { Camera } from './Camera';
import { strings } from './strings';

const fake = vi.hoisted(() => ({
  detect: vi.fn(),
  close: vi.fn(),
  api: vi.fn(),
}));
vi.mock('./api', async (importOriginal) => ({
  ...(await importOriginal<typeof import('./api')>()),
  api: fake.api,
}));
vi.mock('@mediapipe/tasks-vision', () => ({
  FilesetResolver: { forVisionTasks: async () => ({}) },
  HolisticLandmarker: {
    createFromOptions: async () => ({
      detectForVideo: fake.detect,
      close: fake.close,
    }),
  },
}));
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

it.each([true, false])(
  'honors is_confident=%s, sends coordinates only, releases tracks',
  async (confident) => {
    vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
    const stop = vi.fn();
    const getUserMedia = vi.fn().mockResolvedValue({
      getVideoTracks: () => [{}],
      getTracks: () => [{ stop }],
    });
    vi.stubGlobal('navigator', { mediaDevices: { getUserMedia } });
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined);
    vi.spyOn(HTMLMediaElement.prototype, 'readyState', 'get').mockReturnValue(
      4,
    );
    let time = 0;
    vi.spyOn(
      HTMLMediaElement.prototype,
      'currentTime',
      'get',
    ).mockImplementation(() => ++time);
    let tick: FrameRequestCallback = () => {};
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
      tick = cb;
      return 1;
    });
    vi.stubGlobal('cancelAnimationFrame', vi.fn());
    const points = Array.from({ length: 21 }, (_, i) => ({ x: i, y: 0, z: 0 }));
    fake.detect.mockReturnValue({
      poseLandmarks: [points],
      leftHandLandmarks: [points],
      rightHandLandmarks: [],
    });
    fake.api.mockResolvedValue({
      is_confident: confident,
      top_k: ['A', 'B', 'C'].map((label, i) => ({
        label,
        confidence: 0.45 - 0.15 * i,
      })),
    });
    const host = document.createElement('div');
    document.body.append(host);
    const root = createRoot(host);
    const click = async (selector: string) =>
      act(async () => {
        host.querySelector<HTMLElement>(selector)!.click();
      });
    try {
      await act(async () =>
        root.render(<Camera t={strings.en} report={vi.fn()} />),
      );
      await click('.primary');
      expect(getUserMedia).not.toHaveBeenCalled();
      await click('input');
      await click('.primary');
      expect(getUserMedia).toHaveBeenCalledWith(
        expect.objectContaining({ audio: false }),
      );
      await click('.primary');
      await act(async () => {
        for (let j = 0; j < 10; j++) tick(j);
      });
      await click('.primary');
      expect(fake.api).toHaveBeenCalledWith(
        'predict',
        'POST',
        { vocab_version: 'v1', frames: expect.any(Array) },
        expect.anything(),
      );
      expect(host.querySelectorAll('.match')).toHaveLength(3);
      expect(host.querySelectorAll('.sentence span')).toHaveLength(
        confident ? 1 : 0,
      );
      await act(async () =>
        host.querySelectorAll<HTMLButtonElement>('.match')[1].click(),
      );
      expect(host.querySelectorAll('.sentence span')).toHaveLength(1);
      expect(host.querySelector('.sentence span')?.textContent).toBe('B');
      await click('.secondary');
      expect(stop).toHaveBeenCalledOnce();
      expect(fake.close).toHaveBeenCalledOnce();
    } finally {
      await act(async () => root.unmount());
      host.remove();
    }
  },
);
