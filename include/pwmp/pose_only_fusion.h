#ifndef PWMP_POSE_ONLY_FUSION_H_
#define PWMP_POSE_ONLY_FUSION_H_

#include "pwmp/pose_only.h"
#include "pwmp/solver_common.h"

namespace pwmp {

enum class FusionInnerMethod {
  kUnweighted = 0,  // 点全局 LS + 线两步法
  kWeighted = 1     // 点两两 PWMP + 线两两加权融合
};

struct FusionLsOptions {
  int max_iterations = kDefaultMaxIterations;
  int window = 0;  // 0 表示使用全部观测
  bool use_huber = true;
  double huber_delta_px = kHuberDeltaPx;

  int gauge_first = 0;
  int gauge_last = -1;
  double scale_constraint_weight = kDefaultScaleWeight;
  double gauge_baseline = -1.0;  // > 0 时覆盖由初始位姿得到的 L0

  double lambda_init = 1e-4;
  double cost_tol = kDefaultStopRelCost;
  double step_tol = kDefaultStopStep;
  FusionInnerMethod inner_method = FusionInnerMethod::kUnweighted;
};

// 点线联合纯位姿：点、线特征由选定的内层求解器消元，外层 LM 只优化位姿。
PoseOnlyResult runPointLinePoseOnly(const Dataset& data,
                                    const FusionLsOptions& options);

}  // namespace pwmp

#endif  // PWMP_POSE_ONLY_FUSION_H_
