import { Segment } from './landmarks';

// Distances are in shoulder widths. Only compare points tracked in both frames.
function moved(previous: number[], current: number[]) {
  for (const start of [0, 64]) {
    if (!previous[start + 63] || !current[start + 63]) continue;
    for (const joint of [0, 4, 8, 12, 16, 20]) {
      const i = start + joint * 3;
      if (
        Math.hypot(previous[i] - current[i], previous[i + 1] - current[i + 1]) >
        0.045
      )
        return true;
    }
  }
  return false;
}

// One explicit activation captures at most one sign. Keep four frames of lead-in.
export class Motion {
  private lead: number[][] = [];
  private changes = 0;
  private previous?: number[];
  private quietSince = 0;
  private active?: Segment;
  push(frame: number[] | null, now: number) {
    const moving = !!(this.previous && frame && moved(this.previous, frame));
    this.previous = frame ?? undefined;
    if (!this.active) {
      if (!frame) {
        this.changes = 0;
        return;
      }
      this.lead.push(frame);
      if (this.lead.length > 4) this.lead.shift();
      this.changes = moving ? this.changes + 1 : 0;
      if (this.changes < 2) return;
      this.active = new Segment();
      this.lead.forEach((row) => this.active!.push(row));
      this.lead = [];
      this.quietSince = now;
    } else {
      this.active.push(frame);
      if (moving) this.quietSince = now;
    }
    return {
      segment: this.active,
      done:
        this.active.length >= 90 ||
        (this.active.length >= 8 && now - this.quietSince >= 650),
    };
  }
}
