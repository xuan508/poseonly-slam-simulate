#include "pwmp/g2o_line.h"

#include <cmath>

#include "pwmp/compute_counter.h"

namespace pwmp {

void VertexLine::oplusImpl(const double* update) {
  Eigen::Vector3d d = _estimate.d;
  Eigen::Vector3d q = _estimate.q;

  Eigen::Index min_idx = 0;
  d.cwiseAbs().minCoeff(&min_idx);
  Eigen::Vector3d axis = Eigen::Vector3d::Zero();
  axis[min_idx] = 1.0;

  const Eigen::Vector3d u1 = d.cross(axis).normalized();
  const Eigen::Vector3d u2 = d.cross(u1).normalized();

  Eigen::Vector3d d_new = d + update[0] * u1 + update[1] * u2;
  if (d_new.norm() < 1e-12) d_new = d;
  d_new.normalize();

  Eigen::Vector3d q_new = q + update[2] * u1 + update[3] * u2;
  q_new -= q_new.dot(d_new) * d_new;

  if (d_new.allFinite() && q_new.allFinite()) {
    _estimate.d = d_new;
    _estimate.q = q_new;
  }
}

void EdgeLineProjection::computeError() {
  pwmp::countComputeError();
  const VertexLine* vline = static_cast<const VertexLine*>(_vertices[0]);
  const VertexVIPose* vpose = static_cast<const VertexVIPose*>(_vertices[1]);
  const LineState& line = vline->estimate();
  const VIPose& pose = vpose->estimate();

  // Plucker line in the camera frame:
  //   d_c = R d,  m_c = R m + t x d_c,  m = q x d
  // The plane through the camera center and the line has normal m_c, so the
  // image line is l_pred ~ K^{-T} m_c.
  const Eigen::Vector3d d_w = line.d;
  const Eigen::Vector3d m_w = line.q.cross(line.d);
  const Eigen::Matrix3d R = pose.Rcw;
  const Eigen::Vector3d t = pose.tcw;
  const Eigen::Vector3d d_c = R * d_w;
  const Eigen::Vector3d m_c = R * m_w + t.cross(d_c);

  // Solve K^T l = m_c explicitly.
  Eigen::Vector3d l_pred;
  l_pred.x() = m_c.x() / fx;
  l_pred.y() = m_c.y() / fy;
  l_pred.z() = m_c.z() - cx * l_pred.x() - cy * l_pred.y();
  const double norm = std::hypot(l_pred.x(), l_pred.y());
  if (!l_pred.allFinite() || norm < 1e-12) {
    _error << 1e6, 1e6;
    return;
  }
  l_pred /= norm;

  const Eigen::Vector2d obs0 = _measurement.head<2>();
  const Eigen::Vector2d obs1 = _measurement.tail<2>();
  const Eigen::Vector3d l_obs =
      Eigen::Vector3d(obs0.x(), obs0.y(), 1.0)
          .cross(Eigen::Vector3d(obs1.x(), obs1.y(), 1.0));
  if (l_pred.dot(l_obs) < 0.0) l_pred = -l_pred;

  _error << l_pred.dot(Eigen::Vector3d(obs0.x(), obs0.y(), 1.0)),
      l_pred.dot(Eigen::Vector3d(obs1.x(), obs1.y(), 1.0));
}

}  // namespace pwmp
