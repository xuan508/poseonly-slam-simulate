#ifndef PWMP_POSE_ONLY_LS_H_
#define PWMP_POSE_ONLY_LS_H_

#include "pwmp/pose_only.h"
#include "pwmp/solver_common.h"

namespace pwmp {

enum class PointInnerMethod {
  kUnweightedLS = 0,  // A p = b，其中 A = sum(I - d d^T)
  kPwmpPairwise = 1   // 两两 PWMP + CRLB 信息矩阵加权融合
};

struct PointLsOptions {
  // 与 BA 基线统一：跑到收敛，不做提前停止。
  int max_iterations = kDefaultMaxIterations;
  // 每个特征最多保留这么多观测（0 = 全部）。
  int window = 0;
  PointInnerMethod inner_method = PointInnerMethod::kUnweightedLS;
  bool use_huber = true;
  double huber_delta_px = kHuberDeltaPx;

  // 全局规范：固定第 0 帧，并约束首尾基线长度。
  int gauge_first = 0;
  int gauge_last = -1;  // -1 表示 M-1
  double scale_constraint_weight = kDefaultScaleWeight;
  double gauge_baseline = -1.0;  // > 0 时覆盖由初始位姿得到的 L0

  double lambda_init = 1e-4;
  double cost_tol = kDefaultStopRelCost;
  double step_tol = kDefaultStopStep;
};

// 点不加权纯位姿：
//   内层：全帧不加权全局 LS，p* = (sum(I-dd^T))^{-1} sum(I-dd^T)c
//   外层：像素等价矢量残差 f*(d × (p*-c))/||p*-c||
//   求解：交替 LM，每一步内固定 p*
PoseOnlyResult runPointUnweightedPoseOnly(const Dataset& data,
                                          const PointLsOptions& options);

// PWMP 两两 + CRLB 信息矩阵加权融合的内层求解器。
PoseOnlyResult runPointWeightedPoseOnly(const Dataset& data,
                                        const PointLsOptions& options);

}  // namespace pwmp

#endif  // PWMP_POSE_ONLY_LS_H_
