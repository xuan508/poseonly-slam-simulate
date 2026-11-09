#!/usr/bin/env bash
# Build, run the implemented methods on the default dataset, and compare.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

cmake --build build -j"$(nproc)"
(cd build && ctest --output-on-failure)

./build/run_ba --data data/dataset --out results/ba --max-iter 100
./build/run_pose_only --method original3frame --data data/dataset \
  --out results/pose_only/original3frame --max-iter 100
./build/run_pose_only --method point_unweighted --data data/dataset \
  --out results/pose_only/point_unweighted --max-iter 20
./build/run_pose_only --method point_weighted --data data/dataset \
  --out results/pose_only/point_weighted --max-iter 20
./build/run_pose_only --method line_unweighted --data data/dataset \
  --out results/pose_only/line_unweighted --max-iter 20
./build/run_pose_only --method line_weighted --data data/dataset \
  --out results/pose_only/line_weighted --max-iter 20

python3 scripts/compare_results.py --results results --out results/comparison
echo "完成：results/comparison/"
