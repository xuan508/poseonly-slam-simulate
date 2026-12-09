#ifndef PWMP_G2O_POSE_ONLY_EDGES_H_
#define PWMP_G2O_POSE_ONLY_EDGES_H_

#include <istream>
#include <vector>

#include <Eigen/Core>
#include <g2o/core/base_multi_edge.h>

#include "g2o_optimization/vertex_vi_pose.h"
#include "pwmp/types.h"

namespace pwmp {

// Pose-only point constraint over one feature track. The vertices are the
// window of frames; computeError() reconstructs the 3D point from the whole
// window and emits the angular residual of every observation. This mirrors the
// hand-written eliminated-feature cost, so the two implementations see the
// same objective.
class EdgePoseOnlyPoint
    : public g2o::BaseMultiEdge<Eigen::Dynamic, Eigen::VectorXd> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  bool read(std::istream&) override { return false; }
  bool write(std::ostream&) const override { return false; }

  void computeError() override;
  void linearizeOplus() override;

  void setData(const std::vector<Eigen::Vector2d>& uvs,
               const CameraIntrinsics& K, bool weighted);

 private:
  std::vector<Eigen::Vector2d> uvs_;
  std::vector<int> frame_ids_;
  std::vector<Pose> poses_;
  CameraIntrinsics K_;
  bool weighted_ = false;
};

// Pose-only line constraint. Emits the two endpoint pixel distances for every
// observation in the window.
class EdgePoseOnlyLine
    : public g2o::BaseMultiEdge<Eigen::Dynamic, Eigen::VectorXd> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  bool read(std::istream&) override { return false; }
  bool write(std::ostream&) const override { return false; }

  void computeError() override;
  void linearizeOplus() override;

  void setData(const std::vector<Eigen::Vector3d>& lines,
               const std::vector<Eigen::Vector2d>& uv0,
               const std::vector<Eigen::Vector2d>& uv1,
               const CameraIntrinsics& K, bool weighted);

 private:
  std::vector<Eigen::Vector3d> lines_;
  std::vector<Eigen::Vector2d> uv0_;
  std::vector<Eigen::Vector2d> uv1_;
  std::vector<int> frame_ids_;
  std::vector<Pose> poses_;
  CameraIntrinsics K_;
  bool weighted_ = false;
};

}  // namespace pwmp

#endif  // PWMP_G2O_POSE_ONLY_EDGES_H_
