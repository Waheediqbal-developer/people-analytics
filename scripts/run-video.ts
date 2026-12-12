/* Run the people-analytics engine on a video file, headless, with the same code the browser uses.
   Frames are letterboxed by ffmpeg exactly like the browser does (640x384, grey 114 padding).
   Usage: npx tsx scripts/run-video.ts <video> [--line ax,ay,bx,by] [--fps 15] [--json] [--dump tracks.json]  */
import { spawn, execFileSync } from "node:child_process";
import * as ort from "onnxruntime-web";
import { readFileSync } from "node:fs";
import { decode, IN_W, IN_H } from "../src/detector";
import { Tracker } from "../src/tracker";
import { Analytics } from "../src/analytics";

const args = process.argv.slice(2);
const file = args[0];
const opt = (k: string) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : undefined; };
const fps = Number(opt("--fps") ?? 15);
const line = (opt("--line") ?? "0.5,0.25,0.5,0.95").split(",").map(Number);

const probe = execFileSync("ffprobe", ["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", file]).toString().trim().split(",").map(Number);
const [W, H] = probe;
const r = Math.min(IN_W / W, IN_H / H), sw = Math.round(W * r), sh = Math.round(H * r);
const lb = { r, left: Math.floor((IN_W - sw) / 2), top: Math.floor((IN_H - sh) / 2) };

(async () => {
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(readFileSync(new URL("../models/people-yolo26n.onnx", import.meta.url).pathname));
  const ff = spawn("ffmpeg", ["-loglevel", "error", "-i", file, "-vf", `fps=${fps},scale=${sw}:${sh},pad=${IN_W}:${IN_H}:${lb.left}:${lb.top}:color=0x727272`, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]);
  const tracker = new Tracker(), an = new Analytics();
  an.line = { a: { x: line[0], y: line[1] }, b: { x: line[2], y: line[3] } };
  const frameBytes = IN_W * IN_H * 3, n = IN_W * IN_H, x = new Float32Array(3 * n);
  let buf = Buffer.alloc(0), frame = 0, ms = 0, peak = 0;
  const dump: { t: number; tracks: { id: number; box: number[] }[] }[] = [];
  for await (const chunk of ff.stdout) {
    buf = Buffer.concat([buf, chunk]);
    while (buf.length >= frameBytes) {
      const px = buf.subarray(0, frameBytes); buf = buf.subarray(frameBytes);
      for (let i = 0; i < n; i++) { x[i] = px[3 * i] / 255; x[n + i] = px[3 * i + 1] / 255; x[2 * n + i] = px[3 * i + 2] / 255; }
      const t0 = performance.now();
      const out = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", x, [1, 3, IN_H, IN_W]) });
      const o = out[session.outputNames[0]];
      const dets = decode(o.data as Float32Array, o.dims[2] as number, lb, W, H);
      ms += performance.now() - t0;
      const t = frame / fps;
      const tracks = tracker.update(dets, t);
      an.update(tracks, W, H, t);
      peak = Math.max(peak, tracks.length);
      dump.push({ t, tracks: tracks.map((k) => ({ id: k.id, box: k.box.map((v) => Math.round(v)) })) });
      frame++;
    }
  }
  const res = { file, frames: frame, in: an.counts.in, out: an.counts.out, uniquePeople: an.update([], W, H, frame / fps).unique, peakPeople: peak, msPerFrame: +(ms / frame).toFixed(1) };
  const dumpPath = opt("--dump");
  if (dumpPath) (await import("node:fs")).writeFileSync(dumpPath, JSON.stringify({ W, H, fps, line, events: an.events.slice().reverse(), frames: dump }));
  console.log(args.includes("--json") ? JSON.stringify(res) : res);
})();
