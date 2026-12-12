/* People analytics on top of tracks: line-crossing counts, zones (occupancy, dwell time,
   long-stay alerts), and a movement heatmap. Each person is located by the bottom centre
   of their box (their feet), which is where they stand on the floor plan.
   All geometry is in normalised frame coordinates (0..1), so it survives any resize.
   Times are video seconds, so slow processing never inflates dwell times. */
import type { Track } from "./tracker";

export type Point = { x: number; y: number };
export type Line = { a: Point; b: Point };
export type Zone = { id: string; name: string; poly: Point[]; alertAfter: number };
export type Event = { time: number; kind: "in" | "out" | "enter" | "leave" | "alert"; id: number; zone?: string; text: string };

export const feet = (t: Track, w: number, h: number): Point => ({ x: (t.box[0] + t.box[2]) / 2 / w, y: t.box[3] / h });

const cross = (o: Point, a: Point, b: Point) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

/** True if segment p1-p2 properly crosses segment q1-q2. */
export function segmentsCross(p1: Point, p2: Point, q1: Point, q2: Point): boolean {
  const d1 = cross(q1, q2, p1), d2 = cross(q1, q2, p2), d3 = cross(p1, p2, q1), d4 = cross(p1, p2, q2);
  return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
}

/** Ray casting point-in-polygon. */
export function inPolygon(p: Point, poly: Point[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i], b = poly[j];
    if ((a.y > p.y) !== (b.y > p.y) && p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x) inside = !inside;
  }
  return inside;
}

type ZoneState = { enteredAt: Map<number, number>; outsideSince: Map<number, number>; alerted: Set<number>; visitors: Set<number> };

export class Analytics {
  line: Line | null = null;
  zones: Zone[] = [];
  counts = { in: 0, out: 0 };
  events: Event[] = [];
  heat: Float32Array;
  peak = 0;
  private last = new Map<number, { p: Point; t: number }>();     // previous feet position per track
  private lastCross = new Map<number, number>();                 // time of last counted crossing
  private zs = new Map<string, ZoneState>();
  private seen = new Set<number>();

  /** A person must be outside a zone this long (s) before they count as having left; stops flicker at zone edges. */
  leaveAfter = 0.7;

  constructor(public gridW = 64, public gridH = 36, public minCrossGap = 0.6) {
    this.heat = new Float32Array(gridW * gridH);
  }

  reset() {
    this.counts = { in: 0, out: 0 }; this.events = []; this.heat.fill(0); this.peak = 0;
    this.last.clear(); this.lastCross.clear(); this.zs.clear(); this.seen.clear();
  }

  setZones(zones: Zone[]) { this.zones = zones; for (const id of [...this.zs.keys()]) if (!zones.some((z) => z.id === id)) this.zs.delete(id); }

  private log(e: Event) { this.events.unshift(e); if (this.events.length > 200) this.events.pop(); }

  /** Feed the tracks visible in this frame. Returns live per-zone occupancy and dwell. */
  update(tracks: Track[], w: number, h: number, time: number) {
    const present = new Set<number>();
    for (const t of tracks) {
      const p = feet(t, w, h);
      present.add(t.id);
      this.seen.add(t.id);

      // heatmap: one vote per person per frame, at their feet
      const gx = Math.min(this.gridW - 1, Math.max(0, Math.floor(p.x * this.gridW)));
      const gy = Math.min(this.gridH - 1, Math.max(0, Math.floor(p.y * this.gridH)));
      const k = gy * this.gridW + gx;
      this.heat[k] += 1; if (this.heat[k] > this.peak) this.peak = this.heat[k];

      // line crossing: the path since the last frame must cut the counting line
      const prev = this.last.get(t.id);
      if (this.line && prev && segmentsCross(prev.p, p, this.line.a, this.line.b)) {
        const lastAt = this.lastCross.get(t.id) ?? -Infinity;
        if (time - lastAt >= this.minCrossGap) {           // ignore jitter right on the line
          const dir = cross(this.line.a, this.line.b, p) > 0 ? "in" : "out";
          this.counts[dir]++; this.lastCross.set(t.id, time);
          this.log({ time, kind: dir, id: t.id, text: `#${t.id} crossed ${dir === "in" ? "in" : "out"}` });
        }
      }
      this.last.set(t.id, { p, t: time });

      // zones
      for (const z of this.zones) {
        let s = this.zs.get(z.id);
        if (!s) { s = { enteredAt: new Map(), outsideSince: new Map(), alerted: new Set(), visitors: new Set() }; this.zs.set(z.id, s); }
        const inside = inPolygon(p, z.poly);
        if (inside) {
          s.outsideSince.delete(t.id);                        // back in before the grace period ended
          if (!s.enteredAt.has(t.id)) {
            s.enteredAt.set(t.id, time); s.visitors.add(t.id);
            this.log({ time, kind: "enter", id: t.id, zone: z.name, text: `#${t.id} entered ${z.name}` });
          }
        } else if (s.enteredAt.has(t.id)) {
          const since = s.outsideSince.get(t.id);
          if (since === undefined) s.outsideSince.set(t.id, time);
          else if (time - since >= this.leaveAfter) this.leave(z, s, t.id, since);
        }
        if (inside && !s.alerted.has(t.id) && time - (s.enteredAt.get(t.id) ?? time) >= z.alertAfter) {
          s.alerted.add(t.id);
          this.log({ time, kind: "alert", id: t.id, zone: z.name, text: `#${t.id} has stayed in ${z.name} over ${z.alertAfter}s` });
        }
      }
    }
    // people who disappeared: close their zone visits
    for (const z of this.zones) {
      const s = this.zs.get(z.id);
      if (s) for (const id of [...s.enteredAt.keys()]) if (!present.has(id)) this.leave(z, s, id, time);
    }
    for (const id of [...this.last.keys()]) if (!present.has(id) && time - this.last.get(id)!.t > 3) this.last.delete(id);

    return {
      people: tracks.length,
      unique: this.seen.size,
      zones: this.zones.map((z) => {
        const s = this.zs.get(z.id);
        const dwell = s ? [...s.enteredAt.values()].map((t0) => time - t0) : [];
        return { id: z.id, name: z.name, occupancy: dwell.length, visitors: s?.visitors.size ?? 0, longest: dwell.length ? Math.max(...dwell) : 0, alerts: s?.alerted.size ?? 0 };
      }),
    };
  }

  /** Seconds each person currently inside the zone has spent there. */
  dwellOf(zoneId: string, id: number, time: number) { const t0 = this.zs.get(zoneId)?.enteredAt.get(id); return t0 === undefined ? null : time - t0; }

  private leave(z: Zone, s: ZoneState, id: number, time: number) {
    const t0 = s.enteredAt.get(id)!;
    s.enteredAt.delete(id); s.outsideSince.delete(id); s.alerted.delete(id);
    this.log({ time, kind: "leave", id, zone: z.name, text: `#${id} left ${z.name} after ${(time - t0).toFixed(1)}s` });
  }
}
