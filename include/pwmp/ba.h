#ifndef PWMP_BA_H_
#define PWMP_BA_H_

#include <vector>

#include <Eigen/Core>

#include "pwmp/dataset.h"

namespace pwmp {

struct BAOptions {
  int max_iterations = 100;
  bool use_huber = true;
  double point_huber_delta = 2.45;  // sqrt(5.991), same as the old point BA
  double line_huber_delta = 3.0;

  // Minimal gauge: fix gauge_first and constrain
  // |c_gauge_last - c_gauge_first| = L0 (from poses_init).
  int gauge_first = 0;
  int gauge_last = -1;  // -1 means M-1
  double scale_constraint_weight = 1e4;
};

struct BAResult {
  bool ok = false;
  std::vector<Pose> poses;

  // Point BA output (point_ids[i] is the original point id).
  std::vector<Eigen::Vector3d> points;
  std::vector<int> point_ids;
  std::vector<Eigen::Vector3d> initial_points;
  std::vector<int> initial_point_ids;

  // Line BA output (line_ids[i] is the original line id).
  std::vector<Eigen::Vector3d> line_dirs;
  std::vector<Eigen::Vector3d> line_closest;
  std::vector<int> line_ids;
  std::vector<Eigen::Vector3d> initial_line_dirs;
  std::vector<Eigen::Vector3d> initial_line_closest;
  std::vector<int> initial_line_ids;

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

// If initial_points is non-null and its size matches data.points_gt, it is
// used as the 3D point initialization (e.g. to mimic the old BAL noisy points).
BAResult runPointBA(const Dataset& data, const BAOptions& options,
                    const std::vector<Eigen::Vector3d>* initial_points = nullptr);

// If initial_dirs/initial_closest are non-null and sizes match data.lines_gt,
// they are used as the 3D line initialization.
BAResult runLineBA(const Dataset& data, const BAOptions& options,
                   const std::vector<Eigen::Vector3d>* initial_dirs = nullptr,
                   const std::vector<Eigen::Vector3d>* initial_closest = nullptr);

}  // namespace pwmp

#endif  // PWMP_BA_H_
