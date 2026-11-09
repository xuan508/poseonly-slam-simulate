#ifndef PWMP_POSE_ONLY_LS_H_
#define PWMP_POSE_ONLY_LS_H_

#include "pwmp/pose_only.h"

namespace pwmp {

enum class PointInnerMethod {
  kUnweightedLS = 0,  // A p = b with A = sum(I - d d^T)
  kPwmpPairwise = 1   // pairwise PWMP + CRLB information-weighted fusion
};

struct PointLsOptions {
  // The angular residual keeps fitting pixel noise after ~20 iterations; the
  // APE against ground truth is best early and then drifts slightly.
  int max_iterations = 20;
  PointInnerMethod inner_method = PointInnerMethod::kUnweightedLS;
  bool use_huber = true;
  double huber_delta_px = 3.0;

  // Global gauge: fix frame 0 and constrain the first-to-last baseline length.
  int gauge_first = 0;
  int gauge_last = -1;  // -1 means M-1
  double scale_constraint_weight = 1e4;

  double lambda_init = 1e-4;
  double cost_tol = 1e-8;
  double step_tol = 1e-9;
};

// Point unweighted pose-only:
//   inner: all-frame unweighted global LS, p* = (sum(I-dd^T))^{-1} sum(I-dd^T)c
//   outer: pixel-equivalent vector residual f*(d x (p*-c))/||p*-c||
//   solver: alternating LM with p* frozen inside each step
PoseOnlyResult runPointUnweightedPoseOnly(const Dataset& data,
                                          const PointLsOptions& options);

// PWMP pairwise + CRLB information-weighted fusion inner solver.
PoseOnlyResult runPointWeightedPoseOnly(const Dataset& data,
                                        const PointLsOptions& options);

}  // namespace pwmp

#endif  // PWMP_POSE_ONLY_LS_H_
