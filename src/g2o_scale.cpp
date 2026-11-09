#include "pwmp/g2o_scale.h"

#include "pwmp/compute_counter.h"

namespace pwmp {

void EdgeScaleBaseline::computeError() {
  countComputeError();
  const auto* v0 = static_cast<const VertexVIPose*>(_vertices[0]);
  const auto* v1 = static_cast<const VertexVIPose*>(_vertices[1]);
  const Eigen::Vector3d c0 =
      -v0->estimate().Rcw.transpose() * v0->estimate().tcw;
  const Eigen::Vector3d c1 =
      -v1->estimate().Rcw.transpose() * v1->estimate().tcw;
  _error[0] = (c1 - c0).norm() - _measurement;
}

}  // namespace pwmp
