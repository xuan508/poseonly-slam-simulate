#ifndef PWMP_POSE_ONLY_H_
#define PWMP_POSE_ONLY_H_

#include <vector>

#include <Eigen/Core>

#include "pwmp/dataset.h"

namespace pwmp {

enum class BaseFrameSelection {
  kFirstLast = 0,   // first and last observed frames of the point
  kMaxParallax = 1  // pair with the largest ray-angle separation
};

struct PoseOnlyOptions {
  int max_iterations = 100;
  bool use_huber = true;
  double huber_delta = 2.45;  // sqrt(5.991), same as the old optimizer1

  // B/F are selected per point from the point's own observation frames.
  BaseFrameSelection base_selection = BaseFrameSelection::kMaxParallax;
  double min_parallax_deg = 0.5;

  // Minimal gauge: fix gauge_first and constrain
  // |c_gauge_last - c_gauge_first| = L0 (from poses_init).
  // The per-point B/F are not necessarily fixed.
  int gauge_first = 0;
  int gauge_last = -1;  // -1 means M-1
  double scale_constraint_weight = 1e4;
};

struct PoseOnlyResult {
  bool ok = false;
  std::vector<Pose> poses;

  // Points reconstructed from the final B/F rays for evaluation only.
  std::vector<Eigen::Vector3d> points;
  std::vector<int> point_ids;

  // Lines reconstructed by the line pose-only methods.
  std::vector<Eigen::Vector3d> line_dirs;
  std::vector<Eigen::Vector3d> line_closest;
  std::vector<int> line_ids;

  double initial_chi2 = 0.0;
  double final_chi2 = 0.0;
  double time_ms = 0.0;
  int iterations = 0;
  size_t num_edges = 0;

  // Diagnostics: graph variables, solved system dimension, computeError calls.
  int num_vertices = 0;
  int graph_dimension = 0;
  int linear_system_dim = 0;
  int num_fixed = 0;
  int num_marginalized = 0;
  long long compute_error_calls = 0;
};

// Three-frame pose-only constraint with per-point B/F selection.
//
// For each point: collect all its observation frames, choose two as B/F
// (first/last or max-parallax), and use the remaining observations as I.
// Each (point, I) observation forms one EdgeMultiFrameSE3ProjectPoint edge.
// The global gauge is fixed by gauge_first / gauge_last.
PoseOnlyResult runOriginalThreeFramePoseOnly(const Dataset& data,
                                             const PoseOnlyOptions& options);

}  // namespace pwmp

#endif  // PWMP_POSE_ONLY_H_
