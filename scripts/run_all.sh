#!/usr/bin/env bash
# Build, run the implemented methods on the default dataset, and compare.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

cmake --build build -j"$(nproc)"
(cd build && ctest --output-on-failure)

# No --max-iter: every method uses the shared stopping rule (relative cost
# decrease < 1e-6, cap 200). Forcing a fixed budget here would reintroduce the
# early-stopping bias this protocol was built to remove.
./build/run_ba --joint --data data/dataset --out results/ba
./build/run_pose_only --method original3frame --data data/dataset \
  --out results/pose_only/original3frame
./build/run_pose_only --method point_unweighted --data data/dataset \
  --out results/pose_only/point_unweighted
./build/run_pose_only --method point_weighted --data data/dataset \
  --out results/pose_only/point_weighted
./build/run_pose_only --method line_unweighted --data data/dataset \
  --out results/pose_only/line_unweighted
./build/run_pose_only --method line_weighted --data data/dataset \
  --out results/pose_only/line_weighted
./build/run_pose_only --method pointline_unweighted --data data/dataset \
  --out results/pose_only/pointline_unweighted
./build/run_pose_only --method pointline_weighted --data data/dataset \
  --out results/pose_only/pointline_weighted

python3 scripts/compare_results.py --results results --out results/comparison
echo "完成：results/comparison/"
