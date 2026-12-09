#ifndef PWMP_BA_H_
#define PWMP_BA_H_

#include <vector>

#include <Eigen/Core>

#include "pwmp/dataset.h"
#include "pwmp/solver_common.h"

namespace pwmp {

struct BAOptions {
  int max_iterations = kDefaultMaxIterations;
  // 每个特征最多保留这么多观测（0 = 全部）。
  int window = 0;
  bool use_huber = true;
  // 与纯位姿求解器统一：2 自由度 95% 的 Huber 阈值。
  double point_huber_delta = kHuberDeltaPx;
  double line_huber_delta = kHuberDeltaPx;

  // 最小规范：固定 gauge_first，并约束
  // |c_gauge_last - c_gauge_first| = L0（默认取自 poses_init，可覆盖）。
  int gauge_first = 0;
  int gauge_last = -1;  // -1 表示 M-1
  double scale_constraint_weight = kDefaultScaleWeight;
  double gauge_baseline = -1.0;  // > 0 时覆盖由初始位姿得到的 L0

  // 统一停止规则：当每次迭代的相对 chi2 下降低于该值时停止。
  double stop_rel_cost = kDefaultStopRelCost;
};

struct BAResult {
  bool ok = false;
  std::vector<Pose> poses;

  // 点 BA 输出（point_ids[i] 是原始点 id）。
  std::vector<Eigen::Vector3d> points;
  std::vector<int> point_ids;
  std::vector<Eigen::Vector3d> initial_points;
  std::vector<int> initial_point_ids;

  // 线 BA 输出（line_ids[i] 是原始线 id）。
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
  bool converged = false;
  double last_relative_change = 0.0;
  double huber_clipped_fraction = 0.0;
  size_t num_edges = 0;

  // 诊断信息：图变量数、求解系统维度、computeError 调用次数。
  int num_vertices = 0;
  int graph_dimension = 0;
  int linear_system_dim = 0;
  int num_fixed = 0;
  int num_marginalized = 0;
  long long compute_error_calls = 0;
};

// 若 initial_points 非空且大小与 data.points_gt 一致，则用它作为 3D 点初值
// （例如模拟旧 BAL 的带噪点）。
BAResult runPointBA(const Dataset& data, const BAOptions& options,
                    const std::vector<Eigen::Vector3d>* initial_points = nullptr);

// 若 initial_dirs/initial_closest 非空且大小与 data.lines_gt 一致，则用它们
// 作为 3D 线初值。
BAResult runLineBA(const Dataset& data, const BAOptions& options,
                   const std::vector<Eigen::Vector3d>* initial_dirs = nullptr,
                   const std::vector<Eigen::Vector3d>* initial_closest = nullptr);

// 点线联合 BA：位姿 + 3D 点 + 3D 线在同一个 g2o 图中。
BAResult runPointLineBA(const Dataset& data, const BAOptions& options);

}  // namespace pwmp

#endif  // PWMP_BA_H_
