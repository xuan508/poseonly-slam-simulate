#!/usr/bin/env bash
# Unified-protocol experiments: E1 (default 50 frames) + E2 (pixel noise sweep)
# + the GT-scale gauge oracle diagnostic. Writes to results_v2/ and never
# touches the existing results/ directory.
#
# Protocol: relative chi2 decrease < 1e-6 (cap 200), Huber delta 2.448 px on
# every residual, hard minimal gauge (frame 0 fixed, end-to-end baseline),
# scale-free APE reported alongside the fixed-gauge APE.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT="${1:-results_v2}"
mkdir -p "$OUT"

run_ba_all() {  # run_ba_all <data> <out> [extra args...]
  local data="$1"; local out="$2"; shift 2
  ./build/run_ba --data "$data" --out "$out" --joint "$@"
}

run_pose_all() {  # run_pose_all <data> <out-root> [extra args...]
  local data="$1"; local out="$2"; shift 2
  for method in original3frame point_unweighted point_weighted \
                line_unweighted line_weighted \
                pointline_unweighted pointline_weighted; do
    ./build/run_pose_only --method "$method" --data "$data" \
      --out "$out/$method" "$@"
  done
}

run_pair() {  # run_pair <data> <root> [extra args...]
  local data="$1"; local root="$2"; shift 2
  run_ba_all "$data" "$root/ba" "$@"
  run_pose_all "$data" "$root/pose_only" "$@"
  python3 scripts/compare_results.py --results "$root" \
    --out "$root/comparison"
}

echo "== E1: default 50-frame dataset =="
run_pair data/dataset "$OUT/e1"

echo "== E2: pixel noise sweep =="
for s in s05 s10 s20; do
  echo "-- sigma dataset $s"
  run_pair "data/noise/$s" "$OUT/e2/$s"
done

echo "== Gauge oracle: GT end-to-end baseline =="
run_pair data/dataset "$OUT/gauge_gt" --gauge-mode gt

echo "完成：$OUT"
