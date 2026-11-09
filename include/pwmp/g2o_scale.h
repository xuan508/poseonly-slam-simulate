#ifndef PWMP_G2O_SCALE_H_
#define PWMP_G2O_SCALE_H_

#include <g2o/core/base_binary_edge.h>

#include "g2o_optimization/vertex_vi_pose.h"

namespace pwmp {

// Minimal-gauge scale constraint: |c_b - c_a| = L0.
// Residual dimension 1; the measurement is L0 (meters).
class EdgeScaleBaseline
    : public g2o::BaseBinaryEdge<1, double, VertexVIPose, VertexVIPose> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  bool read(std::istream&) override { return false; }
  bool write(std::ostream&) const override { return false; }
  void computeError() override;
};

}  // namespace pwmp

#endif  // PWMP_G2O_SCALE_H_
