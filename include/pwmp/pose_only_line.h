#ifndef PWMP_POSE_ONLY_LINE_H_
#define PWMP_POSE_ONLY_LINE_H_

#include "pwmp/pose_only.h"
#include "pwmp/solver_common.h"

namespace pwmp {

enum class LineInnerMethod {
  kUnweightedTwoStep = 0,  // 全帧两步闭式解
  kPairwiseWeighted = 1    // 两两平面求交 + 条件数加权
};

struct LineLsOptions {
  int max_iterations = kDefaultMaxIterations;
  int window = 0;  // 0 表示使用全部观测
  bool use_huber = true;
  double huber_delta_px = kHuberDeltaPx;
  LineInnerMethod inner_method = LineInnerMethod::kUnweightedTwoStep;

  int gauge_first = 0;
  int gauge_last = -1;
  double scale_constraint_weight = kDefaultScaleWeight;
  double gauge_baseline = -1.0;  // > 0 时覆盖由初始位姿得到的 L0

  double lambda_init = 1e-4;
  double cost_tol = kDefaultStopRelCost;
  double step_tol = kDefaultStopStep;
};

// 线不加权纯位姿：
//   内层：全帧两步闭式线三角化
//   外层：在观测端点处计算的图像空间线残差
//   求解：交替 LM，每一步内固定线
PoseOnlyResult runLineUnweightedPoseOnly(const Dataset& data,
                                         const LineLsOptions& options);

// 方案中的线加权方法：两两平面求交 + 条件数权重融合。
PoseOnlyResult runLineWeightedPoseOnly(const Dataset& data,
                                       const LineLsOptions& options);

}  // namespace pwmp

#endif  // PWMP_POSE_ONLY_LINE_H_
