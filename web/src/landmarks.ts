type Point = { x: number; y: number; z: number };
type Result = {
  poseLandmarks: Point[][];
  leftHandLandmarks: Point[][];
  rightHandLandmarks: Point[][];
};
const coords = (p: Point) => [p.x, p.y, p.z].map(Math.fround);
const valid = (point: Point) => point && coords(point).every(Number.isFinite);

export function normalize(result: Result): number[] | null {
  const pose = [0, 11, 12, 13, 14, 15, 16].map(
    (i) => result.poseLandmarks[0]?.[i],
  );
  if (!pose.every(valid)) return null;
  const l = coords(pose[1]),
    r = coords(pose[2]);
  const width = Math.fround(Math.hypot(l[0] - r[0], l[1] - r[1]));
  if (width < 1e-6) return null;
  const mid = l.map((n, i) => Math.fround((n + r[i]) / 2));
  const norm = (p: Point) =>
    coords(p).map((v, i) => Math.fround(Math.fround(v - mid[i]) / width));
  const hand = (points: Point[] | undefined) =>
    points?.length === 21 && points.every(valid)
      ? [...points.flatMap(norm), 1]
      : Array<number>(64).fill(0);
  return [
    ...hand(result.leftHandLandmarks[0]),
    ...hand(result.rightHandLandmarks[0]),
    ...pose.flatMap(norm),
  ];
}
export function resample(frames: number[][]): number[][] {
  if (!frames.length) throw Error('empty');
  return Array.from({ length: 32 }, (_, j) => {
    const pos = (j * (frames.length - 1)) / 31;
    const lo = frames[Math.floor(pos)],
      hi = frames[Math.ceil(pos)];
    const f = Math.fround(pos - Math.floor(pos));
    const row = lo.map((v, i) =>
      Math.fround(Math.fround(v * Math.fround(1 - f)) + Math.fround(hi[i] * f)),
    );
    for (const flag of [63, 127]) {
      if (lo[flag] !== hi[flag]) {
        const nearest = f < 0.5 ? lo : hi;
        row.splice(flag - 63, 64, ...nearest.slice(flag - 63, flag + 1));
      }
    }
    return row;
  });
}

export class Segment {
  private rows: number[][] = [];
  get length() {
    return this.rows.length;
  }
  push(frame: number[] | null) {
    if (frame && this.length < 90) this.rows.push(frame);
    return this.length === 90;
  }
  finish() {
    const rows = this.rows;
    this.rows = [];
    if (rows.length < 8) return null;
    const result = resample(rows);
    return result.some((row) => row[63] || row[127]) ? result : null;
  }
}
