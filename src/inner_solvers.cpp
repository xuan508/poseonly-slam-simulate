#include "pwmp/inner_solvers.h"

#include <cmath>

#include <Eigen/Dense>

#include "pwmp/compute_counter.h"
#include "pwmp/triangulation.h"

namespace pwmp {
namespace {

Eigen::Vector3d cameraCenter(const Pose& pose) {
  return -pose.R_cw.transpose() * pose.t_cw;
}

Eigen::Vector3d worldRay(const Pose& pose, const Eigen::Vector2d& uv,
                         const CameraIntrinsics& K) {
  const Eigen::Vector3d m((uv.x() - K.cx) / K.fx,
                          (uv.y() - K.cy) / K.fy, 1.0);
  return (pose.R_cw.transpose() * m).normalized();
}

}  // namespace

Eigen::Vector3d observationRay(const Pose& pose, const Eigen::Vector2d& uv,
                               const CameraIntrinsics& K) {
  return worldRay(pose, uv, K);
}

Eigen::Vector3d linePlaneNormal(const Pose& pose, const Eigen::Vector3d& l,
                                const CameraIntrinsics& K) {
  Eigen::Matrix3d Kmat;
  Kmat << K.fx, 0.0, K.cx,
          0.0, K.fy, K.cy,
          0.0, 0.0, 1.0;
  return (pose.R_cw.transpose() * Kmat.transpose() * l).normalized();
}

bool triangulatePointUnweighted(const std::vector<Pose>& poses,
                                const std::vector<int>& frames,
                                const std::vector<Eigen::Vector2d>& uvs,
                                const CameraIntrinsics& K, Eigen::Vector3d* P) {
  return triangulatePoint(frames, uvs, poses, K, P);
}

bool triangulatePointPwmp(const std::vector<Pose>& poses,
                          const std::vector<int>& frames,
                          const std::vector<Eigen::Vector2d>& uvs,
                          const CameraIntrinsics& K, Eigen::Vector3d* P) {
  if (P == nullptr || frames.size() != uvs.size()) return false;
  const size_t n = frames.size();
  if (n < 2) return false;

  std::vector<Eigen::Vector3d> dirs(n);
  std::vector<Eigen::Vector3d> centers(n);
  for (size_t k = 0; k < n; ++k) {
    if (frames[k] < 0 || frames[k] >= static_cast<int>(poses.size())) {
      return false;
    }
    dirs[k] = worldRay(poses[frames[k]], uvs[k], K);
    centers[k] = cameraCenter(poses[frames[k]]);
  }

  const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d info = Eigen::Matrix3d::Zero();
  Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
  int valid_pairs = 0;

  for (size_t i = 0; i + 1 < n; ++i) {
    for (size_t j = i + 1; j < n; ++j) {
      const Eigen::Vector3d baseline = centers[i] - centers[j];
      Eigen::Vector3d v = baseline.cross(dirs[i] + dirs[j]);
      const double v_norm = v.norm();
      if (!std::isfinite(v_norm) || v_norm < 1e-9) continue;
      v /= v_norm;

      const Eigen::Vector3d d_ir = dirs[i] - v.dot(dirs[i]) * v;
      const Eigen::Vector3d d_jr = dirs[j] - v.dot(dirs[j]) * v;
      const Eigen::Vector3d cross = d_ir.cross(d_jr);
      const double cross_norm = cross.norm();
      if (!std::isfinite(cross_norm) || cross_norm < 1e-9) continue;

      const double lambda_i = d_jr.cross(baseline).norm() / cross_norm;
      const double lambda_j = d_ir.cross(baseline).norm() / cross_norm;
      if (!std::isfinite(lambda_i) || !std::isfinite(lambda_j) ||
          lambda_i <= 1e-9 || lambda_j <= 1e-9) {
        continue;
      }

      const Eigen::Vector3d p_ij = centers[i] + lambda_i * d_ir;
      const Eigen::Matrix3d info_ij =
          (1.0 / (lambda_i * lambda_i)) *
              (I3 - dirs[i] * dirs[i].transpose()) +
          (1.0 / (lambda_j * lambda_j)) *
              (I3 - dirs[j] * dirs[j].transpose());
      info += info_ij;
      rhs += info_ij * p_ij;
      ++valid_pairs;
    }
  }

  if (valid_pairs == 0) return false;
  info.diagonal().array() += 1e-9;
  Eigen::LDLT<Eigen::Matrix3d> ldlt(info);
  if (ldlt.info() != Eigen::Success) {
    info.diagonal().array() += 1e-6;
    ldlt.compute(info);
  }
  const Eigen::Vector3d p = ldlt.solve(rhs);
  if (!p.allFinite()) return false;
  *P = p;
  return true;
}

bool triangulateLineUnweighted(const std::vector<Pose>& poses,
                               const std::vector<int>& frames,
                               const std::vector<Eigen::Vector3d>& lines,
                               const CameraIntrinsics& K, Eigen::Vector3d* d,
                               Eigen::Vector3d* q) {
  return triangulateLine(frames, lines, poses, K, d, q);
}

bool triangulateLinePairwiseWeighted(const std::vector<Pose>& poses,
                                     const std::vector<int>& frames,
                                     const std::vector<Eigen::Vector3d>& lines,
                                     const CameraIntrinsics& K,
                                     Eigen::Vector3d* d_out,
                                     Eigen::Vector3d* q_out) {
  if (d_out == nullptr || q_out == nullptr ||
      frames.size() != lines.size()) {
    return false;
  }
  const size_t n = frames.size();
  if (n < 2) return false;

  Eigen::Matrix3d Kmat;
  Kmat << K.fx, 0.0, K.cx,
          0.0, K.fy, K.cy,
          0.0, 0.0, 1.0;

  std::vector<Eigen::Vector3d> normals(n), centers(n);
  for (size_t k = 0; k < n; ++k) {
    if (frames[k] < 0 || frames[k] >= static_cast<int>(poses.size())) {
      return false;
    }
    const Eigen::Vector3d n_c = Kmat.transpose() * lines[k];
    normals[k] = (poses[frames[k]].R_cw.transpose() * n_c).normalized();
    centers[k] = cameraCenter(poses[frames[k]]);
  }

  Eigen::Matrix3d M_direction = Eigen::Matrix3d::Zero();
  std::vector<Eigen::Vector3d> pair_points;
  std::vector<double> pair_weights;
  double weight_sum = 0.0;
  int valid_pairs = 0;

  for (size_t i = 0; i + 1 < n; ++i) {
    for (size_t j = i + 1; j < n; ++j) {
      Eigen::Vector3d d_ij = normals[i].cross(normals[j]);
      const double sin_theta = d_ij.norm();
      if (!std::isfinite(sin_theta) || sin_theta < 1e-9) continue;
      d_ij /= sin_theta;

      Eigen::Matrix<double, 2, 3> N;
      N.row(0) = normals[i].transpose();
      N.row(1) = normals[j].transpose();
      const Eigen::Matrix2d NNt = N * N.transpose();
      if (std::abs(NNt.determinant()) < 1e-12) continue;

      const Eigen::Vector2d b(normals[i].dot(centers[i]),
                              normals[j].dot(centers[j]));
      const Eigen::Vector2d alpha = NNt.ldlt().solve(b);
      if (!alpha.allFinite()) continue;
      const Eigen::Vector3d q_ij = N.transpose() * alpha;
      if (!q_ij.allFinite()) continue;

      const double lambda_i = (q_ij - centers[i]).norm();
      const double lambda_j = (q_ij - centers[j]).norm();
      const double w = (sin_theta * sin_theta) /
                       (lambda_i * lambda_i + lambda_j * lambda_j + 1e-9);
      if (!std::isfinite(w) || w <= 0.0) continue;

      M_direction += w * d_ij * d_ij.transpose();
      pair_points.push_back(q_ij);
      pair_weights.push_back(w);
      weight_sum += w;
      ++valid_pairs;
    }
  }

  if (valid_pairs == 0 || weight_sum <= 0.0) return false;

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(M_direction);
  if (eig.info() != Eigen::Success) return false;
  Eigen::Vector3d d = eig.eigenvectors().col(2).normalized();
  if (!d.allFinite()) return false;

  Eigen::Vector3d q = Eigen::Vector3d::Zero();
  for (size_t k = 0; k < pair_points.size(); ++k) {
    const Eigen::Vector3d q_perp =
        pair_points[k] - pair_points[k].dot(d) * d;
    q += pair_weights[k] * q_perp;
  }
  q /= weight_sum;
  q -= q.dot(d) * d;
  if (!q.allFinite()) return false;

  *d_out = d;
  *q_out = q;
  return true;
}

Eigen::Vector2d linePixelResidual(const Pose& pose, const Eigen::Vector2d& uv0,
                                  const Eigen::Vector2d& uv1,
                                  const Eigen::Vector3d& d,
                                  const Eigen::Vector3d& q,
                                  const CameraIntrinsics& K) {
  countComputeError();
  const Eigen::Vector3d m = q.cross(d);
  const Eigen::Matrix3d R = pose.R_cw;
  const Eigen::Vector3d t = pose.t_cw;
  const Eigen::Vector3d d_c = R * d;
  const Eigen::Vector3d m_c = R * m + t.cross(d_c);

  Eigen::Vector3d l_pred;
  l_pred.x() = m_c.x() / K.fx;
  l_pred.y() = m_c.y() / K.fy;
  l_pred.z() = m_c.z() - K.cx * l_pred.x() - K.cy * l_pred.y();
  const double norm = std::hypot(l_pred.x(), l_pred.y());
  if (!l_pred.allFinite() || norm < 1e-12) return Eigen::Vector2d::Zero();
  l_pred /= norm;

  const Eigen::Vector3d h0(uv0.x(), uv0.y(), 1.0);
  const Eigen::Vector3d h1(uv1.x(), uv1.y(), 1.0);
  const Eigen::Vector3d l_obs = h0.cross(h1);
  if (l_pred.dot(l_obs) < 0.0) l_pred = -l_pred;
  return Eigen::Vector2d(l_pred.dot(h0), l_pred.dot(h1));
}

}  // namespace pwmp
