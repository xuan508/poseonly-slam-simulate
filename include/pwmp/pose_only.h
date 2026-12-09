#ifndef PWMP_POSE_ONLY_H_
#define PWMP_POSE_ONLY_H_

#include <vector>

#include <Eigen/Core>

#include "pwmp/dataset.h"
#include "pwmp/solver_common.h"

namespace pwmp {

enum class BaseFrameSelection {
  kFirstLast = 0,   // 该点最早与最晚的观测帧
  kMaxParallax = 1  // 射线夹角最大的一对
};

struct PoseOnlyOptions {
  int max_iterations = kDefaultMaxIterations;
  bool use_huber = true;
  double huber_delta = kHuberDeltaPx;

  // B/F 从每个点自身的观测帧中逐点选取。
  BaseFrameSelection base_selection = BaseFrameSelection::kMaxParallax;
  double min_parallax_deg = 0.5;

  // 最小规范：固定 gauge_first，并约束
  // |c_gauge_last - c_gauge_first| = L0（默认取自 poses_init，可覆盖）。
  // 逐点的 B/F 不一定是被固定的这两帧。
  int gauge_first = 0;
  int gauge_last = -1;  // -1 表示 M-1
  double scale_constraint_weight = kDefaultScaleWeight;
  double gauge_baseline = -1.0;  // > 0 时覆盖由初始位姿得到的 L0

  double stop_rel_cost = kDefaultStopRelCost;
};

// 仅 g2o 后端在 PWMP_PROFILE 开启时填充的耗时拆解（单位 ms）。
struct EdgeTiming {
  double total_ms = 0.0;

  // 前向 computeError（g2o computeActiveErrors / chi2 重算）
  double point_fwd_inner_ms = 0.0;
  double point_fwd_residual_ms = 0.0;
  double line_fwd_inner_ms = 0.0;
  double line_fwd_residual_ms = 0.0;
  long long point_fwd_calls = 0;
  long long line_fwd_calls = 0;

  // linearizeOplus（数值差分），含内部嵌套的 computeError
  double point_linearize_total_ms = 0.0;
  double point_linearize_inner_ms = 0.0;
  double point_linearize_residual_ms = 0.0;
  double point_linearize_overhead_ms = 0.0;
  double line_linearize_total_ms = 0.0;
  double line_linearize_inner_ms = 0.0;
  double line_linearize_residual_ms = 0.0;
  double line_linearize_overhead_ms = 0.0;
  long long point_linearize_calls = 0;
  long long line_linearize_calls = 0;

  // g2o 组装 / 线性求解 / 更新的剩余时间
  double solve_ms = 0.0;
};

struct PoseOnlyResult {
  bool ok = false;
  std::vector<Pose> poses;

  // 仅用于评估：由最终的 B/F 射线重建出的点。
  std::vector<Eigen::Vector3d> points;
  std::vector<int> point_ids;

  // 由线纯位姿方法重建出的线段。
  std::vector<Eigen::Vector3d> line_dirs;
  std::vector<Eigen::Vector3d> line_closest;
  std::vector<int> line_ids;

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

  // 仅 g2o 后端填充（PWMP_PROFILE 开启时）。
  EdgeTiming timing;
};

// 带逐点 B/F 选择的三帧纯位姿约束。
//
// 对每个点：收集它的全部观测帧，选两帧作为 B/F（最早/最晚或最大视差），
// 其余观测作为 I。每个 (点, I) 观测构成一条 EdgeMultiFrameSE3ProjectPoint 边。
// 全局规范由 gauge_first / gauge_last 固定。
PoseOnlyResult runOriginalThreeFramePoseOnly(const Dataset& data,
                                             const PoseOnlyOptions& options);

}  // namespace pwmp

#endif  // PWMP_POSE_ONLY_H_
