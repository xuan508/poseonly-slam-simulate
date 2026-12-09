#include "pwmp/g2o_pose_only_edges.h"

#include <numeric>

#include "pwmp/compute_counter.h"
#include "pwmp/inner_solvers.h"
#include "pwmp/timing.h"

namespace pwmp {
namespace {

Eigen::Vector3d cameraCenter(const Pose& pose) {
  return -pose.R_cw.transpose() * pose.t_cw;
}

void recordComputeTiming(bool is_line, long long inner_ns,
                         long long total_ns) {
  EdgePhaseTiming& t = edgePhaseTiming();
  if (insideLinearizeOplus()) {
    if (is_line) {
      t.line_jac_inner_ns += inner_ns;
      t.line_jac_residual_ns += total_ns - inner_ns;
    } else {
      t.point_jac_inner_ns += inner_ns;
      t.point_jac_residual_ns += total_ns - inner_ns;
    }
  } else {
    if (is_line) {
      t.line_fwd_inner_ns += inner_ns;
      t.line_fwd_residual_ns += total_ns - inner_ns;
      ++t.line_fwd_calls;
    } else {
      t.point_fwd_inner_ns += inner_ns;
      t.point_fwd_residual_ns += total_ns - inner_ns;
      ++t.point_fwd_calls;
    }
  }
}

Eigen::Vector3d worldRay(const Pose& pose, const Eigen::Vector2d& uv,
                         const CameraIntrinsics& K) {
  const Eigen::Vector3d m((uv.x() - K.cx) / K.fx, (uv.y() - K.cy) / K.fy, 1.0);
  return (pose.R_cw.transpose() * m).normalized();
}

}  // namespace

void EdgePoseOnlyPoint::setData(const std::vector<Eigen::Vector2d>& uvs,
                                const CameraIntrinsics& K, bool weighted) {
  uvs_ = uvs;
  K_ = K;
  weighted_ = weighted;
  frame_ids_.resize(uvs_.size());
  std::iota(frame_ids_.begin(), frame_ids_.end(), 0);
  setDimension(3 * static_cast<int>(uvs_.size()));
  _error.resize(_dimension);
  _error.setZero();
}

void EdgePoseOnlyPoint::linearizeOplus() {
  const bool prof = edgeProfilingEnabled();
  const EdgeProfileClock::time_point t_begin =
      prof ? EdgeProfileClock::now() : EdgeProfileClock::time_point();
  bool& inside = insideLinearizeOplus();
  const bool prev_inside = inside;
  inside = true;

  const Eigen::VectorXd error_before = _error;
  Eigen::VectorXd error_bak(_error.size());
  const double delta = 1e-6;
  const double scalar = 1.0 / (2.0 * delta);
  for (size_t i = 0; i < _vertices.size(); ++i) {
    auto* vi = static_cast<g2o::OptimizableGraph::Vertex*>(_vertices[i]);
    if (vi->fixed()) continue;
    const int vi_dim = vi->dimension();
    Eigen::VectorXd add = Eigen::VectorXd::Zero(vi_dim);
    for (int d = 0; d < vi_dim; ++d) {
      vi->push();
      add(d) = delta;
      vi->oplus(add.data());
      computeError();
      error_bak = _error;
      vi->pop();

      vi->push();
      add(d) = -delta;
      vi->oplus(add.data());
      computeError();
      error_bak -= _error;
      vi->pop();
      add(d) = 0.0;
      _jacobianOplus[i].col(d) = scalar * error_bak;
    }
  }
  _error = error_before;
  inside = prev_inside;
  if (prof) {
    EdgePhaseTiming& t = edgePhaseTiming();
    t.point_linearize_ns +=
        elapsedNs(EdgeProfileClock::now(), t_begin);
    ++t.point_linearize_calls;
  }
}

void EdgePoseOnlyPoint::computeError() {
  const bool prof = edgeProfilingEnabled();
  const EdgeProfileClock::time_point t_begin =
      prof ? EdgeProfileClock::now() : EdgeProfileClock::time_point();

  const int W = static_cast<int>(_vertices.size());
  poses_.resize(W);
  for (int k = 0; k < W; ++k) {
    const auto* v = static_cast<const VertexVIPose*>(_vertices[k]);
    poses_[k].R_cw = v->estimate().Rcw;
    poses_[k].t_cw = v->estimate().tcw;
  }

  Eigen::Vector3d P;
  const bool ok =
      weighted_ ? triangulatePointPwmp(poses_, frame_ids_, uvs_, K_, &P)
                : triangulatePointUnweighted(poses_, frame_ids_, uvs_, K_, &P);
  const EdgeProfileClock::time_point t_inner_end =
      prof ? EdgeProfileClock::now() : EdgeProfileClock::time_point();
  if (!ok) {
    _error.setZero();
    if (prof) {
      const long long inner_ns = elapsedNs(t_inner_end, t_begin);
      recordComputeTiming(false, inner_ns, inner_ns);
    }
    return;
  }

  for (int k = 0; k < W; ++k) {
    countComputeError();
    const Eigen::Vector3d d = worldRay(poses_[k], uvs_[k], K_);
    const Eigen::Vector3d c = cameraCenter(poses_[k]);
    const Eigen::Vector3d delta = P - c;
    const double n = delta.norm();
    if (n < 1e-9) {
      _error.segment<3>(3 * k).setZero();
      continue;
    }
    _error.segment<3>(3 * k) = K_.fx * d.cross(delta) / n;
  }
  if (prof) {
    recordComputeTiming(false, elapsedNs(t_inner_end, t_begin),
                        elapsedNs(EdgeProfileClock::now(), t_begin));
  }
}

void EdgePoseOnlyLine::setData(const std::vector<Eigen::Vector3d>& lines,
                               const std::vector<Eigen::Vector2d>& uv0,
                               const std::vector<Eigen::Vector2d>& uv1,
                               const CameraIntrinsics& K, bool weighted) {
  lines_ = lines;
  uv0_ = uv0;
  uv1_ = uv1;
  K_ = K;
  weighted_ = weighted;
  frame_ids_.resize(lines_.size());
  std::iota(frame_ids_.begin(), frame_ids_.end(), 0);
  setDimension(2 * static_cast<int>(lines_.size()));
  _error.resize(_dimension);
  _error.setZero();
}

void EdgePoseOnlyLine::linearizeOplus() {
  const bool prof = edgeProfilingEnabled();
  const EdgeProfileClock::time_point t_begin =
      prof ? EdgeProfileClock::now() : EdgeProfileClock::time_point();
  bool& inside = insideLinearizeOplus();
  const bool prev_inside = inside;
  inside = true;

  const Eigen::VectorXd error_before = _error;
  Eigen::VectorXd error_bak(_error.size());
  const double delta = 1e-6;
  const double scalar = 1.0 / (2.0 * delta);
  for (size_t i = 0; i < _vertices.size(); ++i) {
    auto* vi = static_cast<g2o::OptimizableGraph::Vertex*>(_vertices[i]);
    if (vi->fixed()) continue;
    const int vi_dim = vi->dimension();
    Eigen::VectorXd add = Eigen::VectorXd::Zero(vi_dim);
    for (int d = 0; d < vi_dim; ++d) {
      vi->push();
      add(d) = delta;
      vi->oplus(add.data());
      computeError();
      error_bak = _error;
      vi->pop();

      vi->push();
      add(d) = -delta;
      vi->oplus(add.data());
      computeError();
      error_bak -= _error;
      vi->pop();
      add(d) = 0.0;
      _jacobianOplus[i].col(d) = scalar * error_bak;
    }
  }
  _error = error_before;
  inside = prev_inside;
  if (prof) {
    EdgePhaseTiming& t = edgePhaseTiming();
    t.line_linearize_ns += elapsedNs(EdgeProfileClock::now(), t_begin);
    ++t.line_linearize_calls;
  }
}

void EdgePoseOnlyLine::computeError() {
  const bool prof = edgeProfilingEnabled();
  const EdgeProfileClock::time_point t_begin =
      prof ? EdgeProfileClock::now() : EdgeProfileClock::time_point();

  const int W = static_cast<int>(_vertices.size());
  poses_.resize(W);
  for (int k = 0; k < W; ++k) {
    const auto* v = static_cast<const VertexVIPose*>(_vertices[k]);
    poses_[k].R_cw = v->estimate().Rcw;
    poses_[k].t_cw = v->estimate().tcw;
  }

  Eigen::Vector3d d, q;
  const bool ok =
      weighted_
          ? triangulateLinePairwiseWeighted(poses_, frame_ids_, lines_, K_, &d,
                                            &q)
          : triangulateLineUnweighted(poses_, frame_ids_, lines_, K_, &d, &q);
  const EdgeProfileClock::time_point t_inner_end =
      prof ? EdgeProfileClock::now() : EdgeProfileClock::time_point();
  if (!ok) {
    _error.setZero();
    if (prof) {
      const long long inner_ns = elapsedNs(t_inner_end, t_begin);
      recordComputeTiming(true, inner_ns, inner_ns);
    }
    return;
  }

  for (int k = 0; k < W; ++k) {
    _error.segment<2>(2 * k) =
        linePixelResidual(poses_[k], uv0_[k], uv1_[k], d, q, K_);
  }
  if (prof) {
    recordComputeTiming(true, elapsedNs(t_inner_end, t_begin),
                        elapsedNs(EdgeProfileClock::now(), t_begin));
  }
}

}  // namespace pwmp
