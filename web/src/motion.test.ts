import { expect, it } from 'vitest';
import { Motion } from './motion';

it('waits through stillness, captures movement and stops on a pause', () => {
  const detector = new Motion();
  const hand = Array<number>(149).fill(0);
  hand[63] = 1;
  for (let i = 0; i < 10; i++)
    expect(detector.push(hand, i * 50)).toBeUndefined();
  expect(detector.push(null, 510)).toBeUndefined();
  for (let i = 0; i < 8; i++) {
    const point = hand.slice();
    point[0] = i * 0.1;
    const state = detector.push(point, 600 + i * 50);
    if (i >= 2) expect(state?.done).toBe(false);
  }
  const end = detector.push(null, 1700);
  expect(end?.done).toBe(true);
  expect(end?.segment.finish()).toHaveLength(32);
});
