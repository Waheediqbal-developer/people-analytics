/* A small ByteTrack-style multi-object tracker.

   Each frame:
   1. Every track predicts where it will be (constant-velocity motion).
   2. Confident detections are matched to tracks by box overlap (IoU), best pairs first.
   3. Low-confidence detections get a second chance to continue confirmed tracks; this is
      the ByteTrack idea, and it keeps people tracked when they are partly hidden.
   4. Unmatched confident detections start tentative tracks, confirmed after a few hits.
   5. Tracks that go unseen for too long are dropped.
   Boxes are [x1, y1, x2, y2] in frame pixels. */

export type Box = [number, number, number, number];
export type Detection = { box: Box; score: number };
export type Track = {
  id: number;
  box: Box;
  vel: [number, number, number, number]; // per-frame change of cx, cy, w, h
  score: number;
  hits: number;
  missed: number;
  confirmed: boolean;
  firstSeen: number; // video time, seconds
  lastSeen: number;
};

export type TrackerOptions = {
  highScore: number;    // detections at or above this can start or continue tracks
  lowScore: number;     // detections between low and high can only continue confirmed tracks
  matchIou: number;     // minimum overlap for a confident match
  lowMatchIou: number;  // stricter overlap for low-confidence matches
  confirmHits: number;  // hits needed before a track counts
  maxMissed: number;    // frames a confirmed track may go unseen
  reidDistance: number; // max centre distance, in body heights, to pick a lost track back up
};

export const DEFAULT_TRACKER: TrackerOptions = { highScore: 0.45, lowScore: 0.15, matchIou: 0.25, lowMatchIou: 0.45, confirmHits: 3, maxMissed: 30, reidDistance: 0.9 };

export function iou(a: Box, b: Box): number {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

const toCxcywh = (b: Box) => [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]] as const;
const fromCxcywh = (cx: number, cy: number, w: number, h: number): Box => [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];

/* Greedy assignment: take the highest-IoU pair, remove both, repeat. Close to optimal for the
   few dozen people in a CCTV frame, and simple to reason about. */
function greedyMatch(tracks: Track[], dets: Detection[], minIou: number) {
  const pairs: [number, number, number][] = [];
  tracks.forEach((t, i) => dets.forEach((d, j) => { const v = iou(t.box, d.box); if (v >= minIou) pairs.push([v, i, j]); }));
  pairs.sort((a, b) => b[0] - a[0]);
  const ut = new Set<number>(), ud = new Set<number>(), matches: [number, number][] = [];
  for (const [, i, j] of pairs) if (!ut.has(i) && !ud.has(j)) { ut.add(i); ud.add(j); matches.push([i, j]); }
  return { matches, freeTracks: tracks.map((_, i) => i).filter((i) => !ut.has(i)), freeDets: dets.map((_, j) => j).filter((j) => !ud.has(j)) };
}

export class Tracker {
  tracks: Track[] = [];
  private nextId = 1;
  constructor(public opt: TrackerOptions = DEFAULT_TRACKER) {}

  reset() { this.tracks = []; this.nextId = 1; }

  update(dets: Detection[], time: number): Track[] {
    const o = this.opt;
    // 1. predict
    for (const t of this.tracks) {
      const [cx, cy, w, h] = toCxcywh(t.box);
      t.box = fromCxcywh(cx + t.vel[0], cy + t.vel[1], Math.max(4, w + t.vel[2]), Math.max(4, h + t.vel[3]));
    }
    const high = dets.filter((d) => d.score >= o.highScore);
    const low = dets.filter((d) => d.score >= o.lowScore && d.score < o.highScore);

    // 2. confident detections against all tracks
    const first = greedyMatch(this.tracks, high, o.matchIou);
    for (const [i, j] of first.matches) this.correct(this.tracks[i], high[j], time);

    // 3. low-confidence detections against the remaining confirmed tracks
    const rest = first.freeTracks.map((i) => this.tracks[i]).filter((t) => t.confirmed);
    const second = greedyMatch(rest, low, o.lowMatchIou);
    const matched = new Set<Track>(first.matches.map(([i]) => this.tracks[i]));
    for (const [i, j] of second.matches) { this.correct(rest[i], low[j], time); matched.add(rest[i]); }

    // 3b. re-identify: a confident detection near a recently lost track continues it, even when
    //     the boxes no longer overlap (the prediction drifts while someone is hidden)
    const lost = this.tracks.filter((t) => t.confirmed && t.missed > 0 && !matched.has(t));
    const reid: [number, Track, number][] = [];
    for (const j of first.freeDets) for (const t of lost) {
      const [tx, ty, , th] = toCxcywh(t.box), [dx, dy, , dh] = toCxcywh(high[j].box);
      const dist = Math.hypot(tx - dx, ty - dy) / Math.max(th, dh);
      const sizeOk = Math.min(th, dh) / Math.max(th, dh) > 0.6;
      if (dist < o.reidDistance && sizeOk) reid.push([dist, t, j]);
    }
    reid.sort((a, b) => a[0] - b[0]);
    const usedDet = new Set<number>();
    for (const [, t, j] of reid) if (!matched.has(t) && !usedDet.has(j)) { this.correct(t, high[j], time); matched.add(t); usedDet.add(j); }
    first.freeDets = first.freeDets.filter((j) => !usedDet.has(j));

    // 5. age unmatched tracks; tentative ones die fast, confirmed ones get grace frames
    for (const t of this.tracks) if (!matched.has(t)) { t.missed++; t.vel = [t.vel[0] * 0.98, t.vel[1] * 0.98, 0, 0]; }
    this.tracks = this.tracks.filter((t) => (t.confirmed ? t.missed <= o.maxMissed : t.missed <= 1));

    // 4. new tentative tracks from unmatched confident detections
    for (const j of first.freeDets) {
      const d = high[j];
      this.tracks.push({ id: 0, box: d.box, vel: [0, 0, 0, 0], score: d.score, hits: 1, missed: 0, confirmed: false, firstSeen: time, lastSeen: time });
    }
    // ids are only handed out on confirmation, so the visible numbers stay small and gap-free
    for (const t of this.tracks) if (!t.confirmed && t.hits >= o.confirmHits) { t.confirmed = true; t.id = this.nextId++; }
    return this.tracks.filter((t) => t.confirmed && t.missed === 0);
  }

  private correct(t: Track, d: Detection, time: number) {
    const [pcx, pcy, pw, ph] = toCxcywh(t.box);
    const [cx, cy, w, h] = toCxcywh(d.box);
    // blend measurement with prediction, then update the velocity estimate
    const nx = pcx + 0.75 * (cx - pcx), ny = pcy + 0.75 * (cy - pcy), nw = pw + 0.6 * (w - pw), nh = ph + 0.6 * (h - ph);
    // the previous corrected centre is the prediction minus one step of velocity
    const ox = pcx - t.vel[0], oy = pcy - t.vel[1];
    t.vel = [0.7 * t.vel[0] + 0.3 * (nx - ox), 0.7 * t.vel[1] + 0.3 * (ny - oy), 0, 0]; // sizes change slowly; don't extrapolate them
    t.box = fromCxcywh(nx, ny, nw, nh);
    t.score = d.score; t.hits++; t.missed = 0; t.lastSeen = time;
  }
}
