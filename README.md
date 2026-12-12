# CCTV people analytics, in the browser

Detects, tracks and counts people in CCTV-style video: counting lines with in/out totals,
zones with occupancy, dwell time and long-stay alerts, and a movement heatmap. It runs
entirely in the browser, so footage and webcam frames never leave the viewer's device.

**Live demo:** https://waheed-iqbal.vercel.app/work/people-analytics

![Tracked shoppers crossing a counting line in a mall corridor](docs/preview.webp)

## How it works

```
video frame ─► letterbox 640×384 ─► YOLO26n (person only, ONNX) ─► boxes + scores
           ─► NMS ─► ByteTrack-style tracker ─► tracks with stable ids
           ─► analytics: line crossings · zones (occupancy, dwell, alerts) · heatmap
```

**Detector.** YOLO26n pretrained on COCO, exported at 384×640 (the shape of a 16:9 frame).
`scripts/export_model.py` cuts the output to the box and the person score
(`[1, 5, 5040]` instead of `[1, 84, 5040]`) and stores the weights as float16 with a cast
back to float32 at load time. That halves the file to **5 MB** while every computation stays
float32: on a test image it finds the same 30 people as the original export.

**Tracker** (`src/tracker.ts`). A small ByteTrack-style tracker written from scratch:
- constant-velocity prediction for every track;
- confident detections matched to tracks by IoU, best pairs first;
- a second pass that lets low-confidence detections continue confirmed tracks, which keeps
  partly hidden people tracked (the ByteTrack idea);
- re-identification of recently lost tracks by distance, for people who were fully hidden;
- tentative tracks that need 3 hits before they get an id, so one-frame false alarms never count.

**Analytics** (`src/analytics.ts`). Each person is located by the bottom centre of their box
(their feet). A crossing is counted when the path between two frames cuts the counting line,
with a short cool-down so someone standing on the line is not counted twice. Zones use
point-in-polygon tests with a 0.7 s grace period before a person counts as having left,
which stops flicker when someone walks along a zone's edge. Times are video time, so slow
processing never inflates dwell times.

## Evaluation

Line-crossing counts were checked by hand: I stepped through every clip frame by frame with
the counting line and the tracker's boxes drawn on, and noted each person whose feet crossed
the line, and in which direction.

| Video | Scene | Hand count (in/out) | Engine (in/out) |
|---|---|---|---|
| synthetic | 5 people walking both ways, made from the model's test images | 2 / 2 | 2 / 2 |
| mall-corridor | high-angle mall camera, groups walking towards it | 7 / 0 | 7 / 0 |
| airport-hall | security hall, one traveller crossing the walkway | 0 / 1 | 0 / 1 |
| london-street | busy pavement; nobody reaches the line within the clip | 0 / 0 | 0 / 0 |

**12 of 12 crossings counted correctly, with no misses and no false counts.** This is a small
test set (four clips, 61 seconds), enough to show the pipeline works end to end, not a
benchmark. Re-run it with `./scripts/eval_counts.sh`.

The browser demo runs the model on the GPU with WebGPU when the browser supports it, and
otherwise on the CPU with several threads (WebAssembly). Threads need the page to be
cross-origin isolated (`Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: credentialless`), and ONNX Runtime's worker scripts must be
served from the same origin with the same embedder policy.

Measured speed:

| Machine | Backend | Time per frame | Frames analysed per second |
|---|---|---|---|
| Laptop (8 cores), Chrome | GPU (WebGPU) | ~121 ms | ~8.4 |
| Same laptop, before WebGPU | CPU, 1 thread | 260–280 ms | ~3.5 |
| Small cloud VM, Node.js | CPU, 1 thread | ~145 ms | ~7 |

Time per frame includes reading the frame's pixels and preparing the input, not just the model.

The video always plays in real time; the demo analyses the newest frame it can. At 3–4
analysed frames per second, people walking at normal speed are still tracked and counted,
because the tracker predicts their motion between frames.

Unit tests (`npm test`, 10 tests) cover the geometry, a person walking across the line,
direction, two people crossing paths without swapping ids, a person hidden for 10 frames,
the low-confidence second pass, false alarms, zone dwell alerts, jitter on the line and
flicker at a zone edge.

## Run it

```bash
npm install
npm test                                            # tracker + analytics tests
npx tsx scripts/run-video.ts clips/mall-corridor.mp4 --line 0.15,0.6,0.92,0.6
./scripts/eval_counts.sh                            # the evaluation table above

pip install -r requirements.txt
python scripts/export_model.py                      # rebuild models/people-yolo26n.onnx
```

`run-video.ts` uses the same engine code as the browser demo, with ffmpeg letterboxing frames
exactly like the browser does. Lines and zones use normalised coordinates (0 to 1).

## Limitations

- People who are mostly out of frame (feet cut off at the bottom edge) are located at the
  frame edge, so lines should not be drawn right at the edges.
- Dense crowds with heavy overlap cause more id switches; the tracker has no appearance model.
- The detector is the general COCO model, not fine-tuned on CCTV footage.

## Credits

Demo clips from Pexels, free under the Pexels License: Anvar Tushakov (mall), Taryn Elliott
(airport), Martyn Day (London); see `clips/CREDITS.md`. Detector: Ultralytics YOLO26n.
