import { expect, it } from 'vitest';
import { execFileSync } from 'node:child_process';
import { normalize, resample, Segment } from './landmarks';

const points = (n: number, offset = 0) =>
  Array.from({ length: n }, (_, i) => ({
    x: i / 10,
    y: i / 12 + offset,
    z: i / 15,
  }));
const fixture = Array.from({ length: 13 }, (_, i) => ({
  poseLandmarks: [points(17, i / 30)],
  leftHandLandmarks: i % 2 ? [points(21)] : [],
  rightHandLandmarks: i < 6 ? [points(21, i / 16)] : [],
}));

it('matches Python v1 for all coordinates, flags and transitions', () => {
  const raw = execFileSync(
    'python',
    [
      '-c',
      `
import sys,json,numpy as np
from ml.extract_landmarks import normalize_frame,resample_frames,POSE_INDICES
def xyz(a):
 return np.array([[p[k] for k in "xyz"] for p in a[0]],dtype=np.float32) if a else None
rows=[normalize_frame(xyz(f["leftHandLandmarks"]),xyz(f["rightHandLandmarks"]),xyz(f["poseLandmarks"])[list(POSE_INDICES)]) for f in json.load(sys.stdin)]
print(json.dumps(resample_frames(np.stack(rows)).tolist()))
`,
    ],
    { cwd: '..', input: JSON.stringify(fixture) },
  );
  const expected: number[][] = JSON.parse(raw.toString());
  const actual = resample(fixture.map((f) => normalize(f)!));
  expect(actual.length).toBe(32);
  for (const [j, row] of actual.entries()) {
    expect(row.length).toBe(149);
    row.forEach((v, i) => expect(v).toBeCloseTo(expected[j][i], 5));
  }
});
it('skips invalid shoulders, keeps absent hands zero and repeats a single frame', () => {
  expect(normalize({ ...fixture[0], poseLandmarks: [] })).toBeNull();
  const f = normalize(fixture[0])!;
  expect(f.slice(0, 64)).toEqual(Array(64).fill(0));
  expect(resample([f])[31]).toEqual(f);
});
it('requires eight frames and a hand, caps at 90 and clears each segment', () => {
  const s = new Segment();
  s.push(null);
  for (let i = 0; i < 7; i++) s.push(normalize(fixture[0]));
  expect(s.finish()).toBeNull();
  for (let i = 0; i < 8; i++) s.push(Array(149).fill(0));
  expect(s.finish()).toBeNull();
  for (let i = 0; i < 91; i++) s.push(normalize(fixture[1]));
  expect(s.length).toBe(90);
  expect(s.finish()).toHaveLength(32);
  expect(s.length).toBe(0);
});
