#ifndef PWMP_POSE_ONLY_LINE_H_
#define PWMP_POSE_ONLY_LINE_H_

#include "pwmp/pose_only.h"

namespace pwmp {

enum class LineInnerMethod {
  kUnweightedTwoStep = 0,  // all-frame two-step closed form
  kPairwiseWeighted = 1    // pairwise plane intersection + conditioning weight
};

struct LineLsOptions {
  int max_iterations = 20;
  bool use_huber = true;
  double huber_delta_px = 3.0;
  LineInnerMethod inner_method = LineInnerMethod::kUnweightedTwoStep;

  int gauge_first = 0;
  int gauge_last = -1;
  double scale_constraint_weight = 1e4;

  double lambda_init = 1e-4;
  double cost_tol = 1e-8;
  double step_tol = 1e-9;
};

// Line unweighted pose-only:
//   inner: all-frame two-step closed-form line triangulation
//   outer: image-space line residual at the observed endpoints
//   solver: alternating LM with the line frozen inside each step
PoseOnlyResult runLineUnweightedPoseOnly(const Dataset& data,
                                         const LineLsOptions& options);

// Plan's line weighted method: pairwise plane intersection + conditioning-weight
// fusion.
PoseOnlyResult runLineWeightedPoseOnly(const Dataset& data,
                                       const LineLsOptions& options);

}  // namespace pwmp

#endif  // PWMP_POSE_ONLY_LINE_H_
