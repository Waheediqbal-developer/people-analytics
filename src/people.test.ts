/* Unit tests for the tracker and analytics, on synthetic scenes with known answers.
   Run: npm test */
import { test } from "node:test";
import assert from "node:assert/strict";
import { Tracker, iou, type Box, type Detection } from "./tracker";
import { Analytics, inPolygon, segmentsCross } from "./analytics";

const W = 640, H = 360, FPS = 15;
const person = (cx: number, cy: number, score = 0.8): Detection => ({ box: [cx - 15, cy - 45, cx + 15, cy + 45] as Box, score });

/** Run frames through tracker + analytics; frame(i) returns that frame's detections. */
function run(n: number, frame: (i: number) => Detection[], setup?: (a: Analytics) => void) {
  const tr = new Tracker(), an = new Analytics();
  setup?.(an);
  const idsPerFrame: number[][] = [];
  for (let i = 0; i < n; i++) {
    const t = i / FPS;
    const tracks = tr.update(frame(i), t);
    an.update(tracks, W, H, t);
    idsPerFrame.push(tracks.map((k) => k.id));
  }
  return { tr, an, idsPerFrame };
}

test("geometry helpers", () => {
  assert.equal(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1);
  assert.equal(iou([0, 0, 10, 10], [20, 20, 30, 30]), 0);
  assert.ok(segmentsCross({ x: 0, y: 0.5 }, { x: 1, y: 0.5 }, { x: 0.5, y: 0 }, { x: 0.5, y: 1 }));
  assert.ok(!segmentsCross({ x: 0, y: 0.5 }, { x: 0.4, y: 0.5 }, { x: 0.5, y: 0 }, { x: 0.5, y: 1 }));
  const sq = [{ x: 0.2, y: 0.2 }, { x: 0.8, y: 0.2 }, { x: 0.8, y: 0.8 }, { x: 0.2, y: 0.8 }];
  assert.ok(inPolygon({ x: 0.5, y: 0.5 }, sq));
  assert.ok(!inPolygon({ x: 0.9, y: 0.5 }, sq));
});

test("one person walking keeps one id and is counted once crossing the line", () => {
  const { an, idsPerFrame } = run(60, (i) => [person(60 + i * 9, 200)], (a) => { a.line = { a: { x: 0.5, y: 0 }, b: { x: 0.5, y: 1 } }; });
  const ids = new Set(idsPerFrame.flat());
  assert.equal(ids.size, 1);
  assert.equal(an.counts.in + an.counts.out, 1);
});

test("direction: walking back counts the other way", () => {
  const { an } = run(120, (i) => [person(i < 60 ? 60 + i * 9 : 600 - (i - 60) * 9, 200)], (a) => { a.line = { a: { x: 0.5, y: 0 }, b: { x: 0.5, y: 1 } }; });
  assert.equal(an.counts.in, 1);
  assert.equal(an.counts.out, 1);
});

test("two people crossing paths keep their own ids", () => {
  const { tr, idsPerFrame } = run(70, (i) => [person(80 + i * 7, 180), person(560 - i * 7, 190)]);
  assert.equal(new Set(idsPerFrame.flat()).size, 2, "no new ids created at the crossing");
  const [a, b] = [...tr.tracks].sort((x, y) => x.id - y.id);
  assert.ok(a.box[0] > b.box[0], "track 1 (started on the left) ends on the right");
});

test("a person hidden for 10 frames comes back with the same id", () => {
  const { idsPerFrame } = run(60, (i) => (i >= 25 && i < 35 ? [] : [person(60 + i * 8, 200)]));
  assert.equal(new Set(idsPerFrame.flat()).size, 1);
});

test("low-confidence detections keep a confirmed track alive (ByteTrack second pass)", () => {
  const { tr } = run(50, (i) => [person(60 + i * 8, 200, i < 20 ? 0.8 : 0.25)]);
  assert.equal(tr.tracks.length, 1);
  assert.equal(tr.tracks[0].missed, 0);
});

test("one-frame false alarms never become tracks", () => {
  const { idsPerFrame } = run(40, (i) => (i % 7 === 0 ? [person(100 + i * 10, 100)] : []));
  assert.equal(idsPerFrame.flat().length, 0);
});

test("zone dwell: alert after the limit, leave event on exit", () => {
  const zone = { id: "z", name: "Counter", poly: [{ x: 0.3, y: 0.3 }, { x: 0.7, y: 0.3 }, { x: 0.7, y: 0.9 }, { x: 0.3, y: 0.9 }], alertAfter: 3 };
  // walk into the zone, stand for 5 s, walk out
  const { an } = run(150, (i) => [person(i < 30 ? 100 + i * 5 : i < 105 ? 250 : 250 + (i - 105) * 9, 200)], (a) => a.setZones([zone]));
  const kinds = an.events.map((e) => e.kind).reverse();
  assert.deepEqual(kinds.filter((k) => k !== "in" && k !== "out"), ["enter", "alert", "leave"]);
});

test("jitter on the line is not double counted", () => {
  // person stops on the line and wobbles across it for a few frames
  const { an } = run(60, (i) => [person(i < 30 ? 100 + i * 7 : 318 + (i % 2 ? 4 : -4), 200)], (a) => { a.line = { a: { x: 0.5, y: 0 }, b: { x: 0.5, y: 1 } }; a.minCrossGap = 2; });
  assert.ok(an.counts.in + an.counts.out <= 2, `counted ${an.counts.in + an.counts.out}`);
});

test("walking along a zone edge does not flicker in and out", () => {
  const zone = { id: "r", name: "Road", poly: [{ x: 0.5, y: 0 }, { x: 1, y: 0 }, { x: 1, y: 1 }, { x: 0.5, y: 1 }], alertAfter: 99 };
  // feet wobble across the zone edge (x = 0.5) every couple of frames while walking down
  const { an } = run(90, (i) => [person(320 + (Math.floor(i / 2) % 2 ? 6 : -6), 120 + i * 2)], (a) => a.setZones([zone]));
  const enters = an.events.filter((e) => e.kind === "enter").length;
  assert.equal(enters, 1, `entered ${enters} times`);
});
