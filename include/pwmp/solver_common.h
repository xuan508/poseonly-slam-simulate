#ifndef PWMP_SOLVER_COMMON_H_
#define PWMP_SOLVER_COMMON_H_

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <Eigen/Core>

#include "pwmp/types.h"

namespace pwmp {

// 所有点/线残差共用的 Huber 阈值。这里用到的残差都是 2 自由度（点残差虽是
// 3 维但秩为 2），因此 sqrt(chi2_{0.95,2}) = sqrt(5.991) 是统计上一致的
// 95% 截断。
constexpr double kHuberDeltaPx = 2.448;

// 统一的、无需真值的停止规则，g2o 基线与交替纯位姿求解器共用。
constexpr int kDefaultMaxIterations = 200;
constexpr double kDefaultStopRelCost = 1e-6;
constexpr double kDefaultStopStep = 1e-6;

// 默认 gauge 权重。纯位姿求解器还会在每次接受步后投影尺度（角残差代价
// 具有尺度不变性），因此该权重实际只对 g2o 起作用，在那里近似硬约束。
constexpr double kDefaultScaleWeight = 1e6;

// 一次只驱动 g2o 优化器走一个 LM 迭代，使纯位姿求解器所用的相对代价停止
// 规则同样适用于 g2o 基线。
// chi2 由调用方从边重新计算：g2o 缓存的 chi2() 可能落后一个迭代，在 LM 拒绝
// 步时甚至可能增大。
// 连续 `kConvergedStreak` 个迭代的相对下降都低于容差时，视为收敛。
template <typename Optimizer, typename ComputeChi2>
int runG2oWithStopRule(Optimizer* optimizer, int max_iterations,
                       double stop_rel_cost, ComputeChi2 compute_chi2,
                       bool* converged, double* last_relative_change) {
  constexpr int kConvergedStreak = 5;
  *converged = false;
  *last_relative_change = 0.0;
  int iterations = 0;
  int small_streak = 0;
  double previous_chi2 = compute_chi2();
  for (int it = 0; it < max_iterations; ++it) {
    const int performed = optimizer->optimize(1);
    ++iterations;
    if (performed == 0) {
      *converged = true;
      break;
    }
    const double chi2 = compute_chi2();
    const double relative =
        (previous_chi2 - chi2) / std::max(1.0, previous_chi2);
    if (std::getenv("PWMP_DEBUG_STOP") != nullptr) {
      std::fprintf(stderr, "  it %3d  chi2 %.6f  rel %.3e  performed %d\n",
                   it + 1, chi2, relative, performed);
    }
    *last_relative_change = relative;
    if (relative >= 0.0 && relative < stop_rel_cost) {
      if (++small_streak >= kConvergedStreak) {
        *converged = true;
        break;
      }
    } else {
      small_streak = 0;
    }
    previous_chi2 = chi2;
  }
  return iterations;
}

inline Eigen::Vector3d poseCenter(const Pose& pose) {
  return -pose.R_cw.transpose() * pose.t_cw;
}

// 硬最小规范：以 c_first 为中心缩放所有光心，使 |c_last - c_first| = L0。
// 保持 `first` 帧不动，且不改变任何尺度不变残差。
inline bool projectScaleGauge(std::vector<Pose>* poses, int first, int last,
                              double L0) {
  if (poses == nullptr) return false;
  const int n = static_cast<int>(poses->size());
  if (first < 0 || last < 0 || first >= n || last >= n || first == last) {
    return false;
  }
  const Eigen::Vector3d c0 = poseCenter((*poses)[first]);
  const Eigen::Vector3d cl = poseCenter((*poses)[last]);
  const double baseline = (cl - c0).norm();
  if (!std::isfinite(baseline) || baseline < 1e-12) return false;
  const double scale = L0 / baseline;
  for (Pose& pose : *poses) {
    const Eigen::Vector3d c = poseCenter(pose);
    pose.t_cw = -pose.R_cw * (c0 + scale * (c - c0));
  }
  return true;
}

}  // namespace pwmp

#endif  // PWMP_SOLVER_COMMON_H_
