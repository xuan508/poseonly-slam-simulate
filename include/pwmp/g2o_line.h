#ifndef PWMP_G2O_LINE_H_
#define PWMP_G2O_LINE_H_

#include <Eigen/Core>
#include <g2o/core/base_binary_edge.h>
#include <g2o/core/base_vertex.h>

#include "g2o_optimization/vertex_vi_pose.h"

namespace pwmp {

// 4-DOF line state: unit direction d and the closest point q to the origin,
// with q . d = 0.
struct LineState {
  Eigen::Vector3d d = Eigen::Vector3d::UnitZ();
  Eigen::Vector3d q = Eigen::Vector3d::Zero();
};

class VertexLine : public g2o::BaseVertex<4, LineState> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  bool read(std::istream&) override { return false; }
  bool write(std::ostream&) const override { return false; }
  void setToOriginImpl() override { _estimate = LineState(); }
  void oplusImpl(const double* update) override;
};

// Residual: signed pixel distances from the two observed endpoints to the
// predicted image line. Measurement is [u0, v0, u1, v1].
class EdgeLineProjection
    : public g2o::BaseBinaryEdge<2, Eigen::Vector4d, VertexLine, VertexVIPose> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  bool read(std::istream&) override { return false; }
  bool write(std::ostream&) const override { return false; }
  void computeError() override;

  double fx = 500.0;
  double fy = 500.0;
  double cx = 320.0;
  double cy = 240.0;
};

}  // namespace pwmp

#endif  // PWMP_G2O_LINE_H_
