#include "pwmp/triangulation.h"

#include <algorithm>
#include <cmath>

#include <Eigen/Dense>

namespace pwmp {
namespace {

Eigen::Vector3d normalizedRay(const Eigen::Vector2d& uv,
                              const CameraIntrinsics& K,
                              const Pose& pose) {
  const Eigen::Vector3d m((uv.x() - K.cx) / K.fx,
                          (uv.y() - K.cy) / K.fy, 1.0);
  return (pose.R_cw.transpose() * m).normalized();
}

Eigen::Vector3d cameraCenter(const Pose& pose) {
  return -pose.R_cw.transpose() * pose.t_cw;
}

Eigen::Vector3d planeNormal(const Eigen::Vector3d& l, const CameraIntrinsics& K,
                            const Pose& pose) {
  Eigen::Matrix3d Kmat;
  Kmat << K.fx, 0.0, K.cx,
          0.0, K.fy, K.cy,
          0.0, 0.0, 1.0;
  const Eigen::Vector3d n_c = Kmat.transpose() * l;
  return (pose.R_cw.transpose() * n_c).normalized();
}

}  // namespace

bool triangulatePoint(const std::vector<int>& frames,
                      const std::vector<Eigen::Vector2d>& uvs,
                      const std::vector<Pose>& poses,
                      const CameraIntrinsics& K,
                      Eigen::Vector3d* P) {
  if (P == nullptr || frames.size() != uvs.size() || frames.size() < 2) {
    return false;
  }

  const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
  Eigen::Vector3d b = Eigen::Vector3d::Zero();
  for (size_t k = 0; k < frames.size(); ++k) {
    if (frames[k] < 0 || frames[k] >= static_cast<int>(poses.size())) {
      return false;
    }
    const Eigen::Vector3d d = normalizedRay(uvs[k], K, poses[frames[k]]);
    const Eigen::Vector3d c = cameraCenter(poses[frames[k]]);
    const Eigen::Matrix3d projector = I3 - d * d.transpose();
    A += projector;
    b += projector * c;
  }

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(A);
  if (eig.info() != Eigen::Success) return false;
  const double largest = std::max(1.0, eig.eigenvalues()[2]);
  if (eig.eigenvalues()[0] <= 1e-9 * largest) return false;

  const Eigen::Vector3d p = A.ldlt().solve(b);
  if (!p.allFinite()) return false;
  *P = p;
  return true;
}

bool triangulateLine(const std::vector<int>& frames,
                     const std::vector<Eigen::Vector3d>& lines,
                     const std::vector<Pose>& poses,
                     const CameraIntrinsics& K,
                     Eigen::Vector3d* d_out,
                     Eigen::Vector3d* q_out) {
  if (d_out == nullptr || q_out == nullptr || frames.size() != lines.size() ||
      frames.size() < 2) {
    return false;
  }

  std::vector<Eigen::Vector3d> normals;
  std::vector<Eigen::Vector3d> centers;
  normals.reserve(frames.size());
  centers.reserve(frames.size());

  Eigen::Matrix3d S = Eigen::Matrix3d::Zero();
  for (size_t k = 0; k < frames.size(); ++k) {
    if (frames[k] < 0 || frames[k] >= static_cast<int>(poses.size())) {
      return false;
    }
    const Eigen::Vector3d n = planeNormal(lines[k], K, poses[frames[k]]);
    const Eigen::Vector3d c = cameraCenter(poses[frames[k]]);
    if (!n.allFinite()) return false;
    normals.push_back(n);
    centers.push_back(c);
    S += n * n.transpose();
  }

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_dir(S);
  if (eig_dir.info() != Eigen::Success) return false;
  // For a consistent set of back-projected planes, the smallest eigenvalue is
  // near zero. If it is comparable to the second one the direction is not
  // determined.
  if (eig_dir.eigenvalues()[0] > 0.5 * eig_dir.eigenvalues()[1]) return false;
  Eigen::Vector3d d = eig_dir.eigenvectors().col(0).normalized();
  if (!d.allFinite()) return false;

  Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
  Eigen::Vector3d b = Eigen::Vector3d::Zero();
  for (size_t k = 0; k < normals.size(); ++k) {
    const Eigen::Vector3d a = normals[k].cross(d);
    A += a * a.transpose();
    b += a * (normals[k].dot(centers[k]));
  }

  // A has a null direction along d. Check that the two perpendicular
  // directions are constrained well enough.
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_m(A);
  if (eig_m.info() != Eigen::Success) return false;
  const double largest = std::max(1.0, eig_m.eigenvalues()[2]);
  if (eig_m.eigenvalues()[1] <= 1e-9 * largest) return false;

  // Adding d d^T fixes the otherwise free component along d; because b is
  // perpendicular to d, the resulting solution also satisfies m . d = 0.
  const Eigen::Matrix3d A_gauge = A + d * d.transpose();
  Eigen::Vector3d m = A_gauge.ldlt().solve(b);
  if (!m.allFinite()) return false;
  m -= m.dot(d) * d;
  const Eigen::Vector3d q = d.cross(m);
  if (!q.allFinite()) return false;

  *d_out = d;
  *q_out = q;
  return true;
}

}  // namespace pwmp
