#ifndef PWMP_POSE_ONLY_G2O_SOLVER_H_
#define PWMP_POSE_ONLY_G2O_SOLVER_H_

#include <vector>

#include "pwmp/dataset.h"
#include "pwmp/pose_only.h"

namespace pwmp {

// 可复用的 g2o 纯位姿求解器：用 EdgePoseOnlyPoint/EdgePoseOnlyLine 构建位姿图
// 并运行 g2o 的 LM。全序列运行器与滑动局部窗口运行器都会用到。
struct PoseOnlyG2OOptions {
  bool use_point = true;
  bool use_line = false;
  bool point_weighted = false;
  bool line_weighted = false;
  // 相对单位点信息矩阵的信息缩放。线残差是相关的（同一条线的两个端点），
  // 因此单位信息可能过度信任线，可调到 1 以下降权。
  double point_information_scale = 1.0;
  double line_information_scale = 1.0;
  int window = 5;  // 每个特征的观测窗口（0 = 全部）
  int max_iterations = kDefaultMaxIterations;
  bool use_huber = true;
  double huber_delta = kHuberDeltaPx;
  double line_huber_delta = kHuberDeltaPx;
  int gauge_first = 0;
  int gauge_last = -1;  // -1 表示 num_frames - 1
  // 额外固定的位姿顶点（例如局部窗口运行中已优化过的历史观测帧）。它们的观测
  // 仍通过纯位姿边约束自由帧。
  std::vector<int> fixed_frame_ids;
  double scale_constraint_weight = kDefaultScaleWeight;
  double gauge_baseline = -1.0;  // > 0 时覆盖由初始位姿得到的 L0
  double stop_rel_cost = kDefaultStopRelCost;
};

PoseOnlyResult runPoseOnlyG2O(const Dataset& data,
                              const PoseOnlyG2OOptions& options);

}  // namespace pwmp

#endif  // PWMP_POSE_ONLY_G2O_SOLVER_H_
