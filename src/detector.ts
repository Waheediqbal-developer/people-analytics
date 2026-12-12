/* Person detection in the browser with ONNX Runtime Web.
   Model: YOLO26n (COCO), exported at 384x640 with only the box + person score kept
   (output [1, 5, 5040]) and float16-stored weights; see scripts/export_model.py. */
import type { Box, Detection } from "./tracker";

/* eslint-disable @typescript-eslint/no-explicit-any */
declare global { interface Window { ort?: any } }

/* ONNX Runtime Web 1.31.1 (WebGPU build), served from this site so that multi-threaded workers
   load from the same origin. The page is cross-origin isolated (see next.config.ts), which is
   what allows several CPU threads when the GPU path is unavailable. */
const ORT = "/ort/";
export const MODEL_URL = "/models/people-yolo26n.onnx"; // where your page serves models/people-yolo26n.onnx
export const IN_W = 640, IN_H = 384;
const NMS_IOU = 0.5, MIN_SCORE = 0.15, MAX_DET = 200;

function loadScript(src: string) {
  return new Promise<void>((resolve, reject) => {
    if (window.ort) return resolve();
    const s = document.createElement("script");
    s.src = src; s.async = true; s.onload = () => resolve(); s.onerror = () => reject(new Error("Couldn't load the inference engine."));
    document.head.appendChild(s);
  });
}

export type Letterbox = { r: number; left: number; top: number };

export class PersonDetector {
  private session: any = null;
  /** Which hardware runs the model: "GPU (WebGPU)" or "CPU, n threads". */
  backend = "";
  private canvas = document.createElement("canvas");
  private ctx: CanvasRenderingContext2D;
  private input = new Float32Array(3 * IN_W * IN_H);

  constructor() {
    this.canvas.width = IN_W; this.canvas.height = IN_H;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true })!;
  }

  async load(onProgress?: (p: number) => void) {
    if (this.session) return;
    await loadScript(`${ORT}ort.webgpu.min.js`);
    const ort = window.ort;
    ort.env.wasm.wasmPaths = ORT;
    const threads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) : 1;
    ort.env.wasm.numThreads = threads;
    const res = await fetch(MODEL_URL);
    if (!res.ok || !res.body) throw new Error(`The model couldn't be downloaded (HTTP ${res.status}).`);
    const total = Number(res.headers.get("content-length")) || 5e6;
    const reader = res.body.getReader(); const chunks: Uint8Array[] = []; let got = 0;
    for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); got += value.length; onProgress?.(Math.min(0.97, got / total)); }
    const buf = new Uint8Array(got); let o = 0; for (const c of chunks) { buf.set(c, o); o += c.length; }

    // Prefer the GPU; fall back to CPU threads if WebGPU is missing or fails on this machine.
    const gpu = (navigator as any).gpu ? await (navigator as any).gpu.requestAdapter().catch(() => null) : null;
    if (gpu) {
      try {
        this.session = await ort.InferenceSession.create(buf, { executionProviders: ["webgpu"], graphOptimizationLevel: "all" });
        await this.warmUp();
        this.backend = "GPU (WebGPU)";
      } catch { this.session = null; }
    }
    if (!this.session) {
      this.session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      await this.warmUp();
      this.backend = `CPU, ${threads} thread${threads > 1 ? "s" : ""}`;
    }
    onProgress?.(1);
  }

  /** One throwaway run, so shader compilation / memory setup doesn't land on the first video frame. */
  private async warmUp() {
    const ort = window.ort;
    await this.session.run({ [this.session.inputNames[0]]: new ort.Tensor("float32", new Float32Array(3 * IN_W * IN_H), [1, 3, IN_H, IN_W]) });
  }

  /** Detect people in a video frame (or image). Boxes come back in source pixels. */
  async detect(src: CanvasImageSource, srcW: number, srcH: number): Promise<{ dets: Detection[]; ms: number }> {
    const t0 = performance.now();
    const r = Math.min(IN_W / srcW, IN_H / srcH);
    const w = Math.round(srcW * r), h = Math.round(srcH * r);
    const lb: Letterbox = { r, left: Math.floor((IN_W - w) / 2), top: Math.floor((IN_H - h) / 2) };
    const c = this.ctx;
    c.fillStyle = "rgb(114,114,114)"; c.fillRect(0, 0, IN_W, IN_H);
    c.drawImage(src, lb.left, lb.top, w, h);
    const px = c.getImageData(0, 0, IN_W, IN_H).data, n = IN_W * IN_H, x = this.input;
    for (let i = 0; i < n; i++) { x[i] = px[4 * i] / 255; x[n + i] = px[4 * i + 1] / 255; x[2 * n + i] = px[4 * i + 2] / 255; }
    const ort = window.ort;
    const out = await this.session.run({ [this.session.inputNames[0]]: new ort.Tensor("float32", x, [1, 3, IN_H, IN_W]) });
    const o = out[this.session.outputNames[0]];
    const dets = decode(o.data as Float32Array, o.dims[2], lb, srcW, srcH);
    return { dets, ms: performance.now() - t0 };
  }
}

function boxIou(a: Box, b: Box) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy; return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9);
}

/** Rows are cx, cy, w, h, person score (model input pixels). Threshold, NMS, then map back to the source. */
export function decode(d: Float32Array, N: number, lb: Letterbox, srcW: number, srcH: number): Detection[] {
  const cand: Detection[] = [];
  for (let i = 0; i < N; i++) {
    const s = d[4 * N + i];
    if (s < MIN_SCORE) continue;
    const cx = d[i], cy = d[N + i], w = d[2 * N + i], h = d[3 * N + i];
    const x1 = (cx - w / 2 - lb.left) / lb.r, y1 = (cy - h / 2 - lb.top) / lb.r, x2 = (cx + w / 2 - lb.left) / lb.r, y2 = (cy + h / 2 - lb.top) / lb.r;
    cand.push({ score: s, box: [Math.max(0, x1), Math.max(0, y1), Math.min(srcW, x2), Math.min(srcH, y2)] });
  }
  cand.sort((a, b) => b.score - a.score);
  const keep: Detection[] = [];
  for (const c of cand) { if (keep.every((k) => boxIou(k.box, c.box) <= NMS_IOU)) keep.push(c); if (keep.length >= MAX_DET) break; }
  return keep;
}
