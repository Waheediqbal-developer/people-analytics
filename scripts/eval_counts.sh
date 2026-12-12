#!/usr/bin/env bash
# Re-run the counting evaluation: engine counts for each test video, next to the hand counts.
# Hand counts were made by stepping through each clip frame by frame with the line drawn on
# (see EVALUATION in README.md). Clips: test/*.mp4 (synthetic) and the demo clips from Pexels.
set -e
cd "$(dirname "$0")/.."
run() { printf "%-22s hand in/out %-5s  " "$1" "$3"; npx tsx scripts/run-video.ts "$2" --line "$4" --json; }
run synthetic       test/synthetic-h264.mp4  2/2  0.5,0.25,0.5,0.95
run mall-corridor   clips/mall-corridor.mp4  7/0  0.15,0.6,0.92,0.6
run airport-hall    clips/airport-hall.mp4   0/1  0.5,0.72,0.5,1
run london-street   clips/london-street.mp4  0/0  0.02,0.84,0.44,0.84
