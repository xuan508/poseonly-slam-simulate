#include "pwmp/pose_only_line.h"

#include <Eigen/Dense>
#include <Eigen/StdVector>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

#include "pwmp/compute_counter.h"
#include "pwmp/triangulation.h"

namespace pwmp {
namespace {

using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;

struct LineTrack {
  int lid = -1;
  std::vector<int> frames;
  std::vector<Eigen::Vector3d> coeffs;  // observed image lines (a, b, c)
  std::vector<Eigen::Vector2d> uv0;
  std::vector<Eigen::Vector2d> uv1;
  Eigen::Vector3d d = Eigen::Vector3d::UnitZ();
  Eigen::Vector3d q = Eigen::Vector3d::Zero();
  bool usable = false;
};

Eigen::Vector3d cameraCenter(const Pose& pose) {
  return -pose.R_cw.transpose() * pose.t_cw;
}

Eigen::Vector2d lineResidual(const Pose& pose, const Eigen::Vector2d& uv0,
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

Pose perturbPose(const Pose& pose, const Vector6d& delta) {
  Pose out;
  const Eigen::Vector3d w = delta.head<3>();
  const double angle = w.norm();
  Eigen::Matrix3d dR = Eigen::Matrix3d::Identity();
  if (angle > 1e-12) dR = Eigen::AngleAxisd(angle, w / angle).toRotationMatrix();
  out.R_cw = dR * pose.R_cw;
  const Eigen::Vector3d c = cameraCenter(pose) + delta.tail<3>();
  out.t_cw = -out.R_cw * c;
  return out;
}

// Pairwise two-plane intersection + conditioning/depth weighted fusion.
// Direction: principal eigenvector of sum w_ij d_ij d_ij^T.
// Position: weighted average of closest points projected perpendicular to d*.
bool solveLinePairwiseWeighted(const std::vector<Pose>& poses,
                               const LineTrack& track,
                               const CameraIntrinsics& K,
                               Eigen::Vector3d* d_out,
                               Eigen::Vector3d* q_out) {
  const size_t n = track.frames.size();
  if (n < 2) return false;

  Eigen::Matrix3d Kmat;
  Kmat << K.fx, 0.0, K.cx,
          0.0, K.fy, K.cy,
          0.0, 0.0, 1.0;

  std::vector<Eigen::Vector3d> normals(n), centers(n);
  for (size_t k = 0; k < n; ++k) {
    const Eigen::Vector3d n_c = Kmat.transpose() * track.coeffs[k];
    normals[k] = (poses[track.frames[k]].R_cw.transpose() * n_c).normalized();
    centers[k] = cameraCenter(poses[track.frames[k]]);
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
      // Plan's first-version conditioning/depth weight (single scalar).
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
  // Eigenvalues are ascending; the principal direction is the last one.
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

bool solveLines(const std::vector<Pose>& poses,
                std::vector<LineTrack>* tracks, const CameraIntrinsics& K,
                LineInnerMethod method) {
  bool any = false;
  for (LineTrack& track : *tracks) {
    Eigen::Vector3d d, q;
    const bool ok =
        method == LineInnerMethod::kPairwiseWeighted
            ? solveLinePairwiseWeighted(poses, track, K, &d, &q)
            : triangulateLine(track.frames, track.coeffs, poses, K, &d, &q);
    if (ok) {
      track.d = d;
      track.q = q;
      track.usable = true;
      any = true;
    } else {
      track.usable = false;
    }
  }
  return any;
}

double computeCost(const std::vector<LineTrack>& tracks,
                   const std::vector<Pose>& poses, const CameraIntrinsics& K,
                   bool robust, double huber_delta, double gauge_weight,
                   int gauge_first, int gauge_last, double L0) {
  double cost = 0.0;
  for (const LineTrack& track : tracks) {
    if (!track.usable) continue;
    for (size_t k = 0; k < track.frames.size(); ++k) {
      const Eigen::Vector2d r =
          lineResidual(poses[track.frames[k]], track.uv0[k], track.uv1[k],
                       track.d, track.q, K);
      const double s = r.norm();
      if (robust && s > huber_delta) {
        cost += 2.0 * huber_delta * s - huber_delta * huber_delta;
      } else {
        cost += s * s;
      }
    }
  }
  const Eigen::Vector3d c_first = cameraCenter(poses[gauge_first]);
  const Eigen::Vector3d c_last = cameraCenter(poses[gauge_last]);
  const double rg = (c_last - c_first).norm() - L0;
  cost += gauge_weight * rg * rg;
  return cost;
}

}  // namespace

PoseOnlyResult runLinePoseOnly(const Dataset& data,
                               const LineLsOptions& options) {
  PoseOnlyResult result;
  const int num_frames = static_cast<int>(data.poses_init.size());
  const int num_lines = static_cast<int>(data.lines_gt.size());
  if (num_frames < 2 || num_lines == 0) return result;

  const int gauge_first = options.gauge_first;
  const int gauge_last =
      options.gauge_last < 0 ? num_frames - 1 : options.gauge_last;
  if (gauge_first < 0 || gauge_first >= num_frames || gauge_last < 0 ||
      gauge_last >= num_frames || gauge_first == gauge_last) {
    return result;
  }

  std::vector<std::vector<int>> obs_by_line(num_lines);
  for (int k = 0; k < static_cast<int>(data.line_obs.size()); ++k) {
    const int lid = data.line_obs[k].line_id;
    if (lid >= 0 && lid < num_lines) obs_by_line[lid].push_back(k);
  }

  std::vector<LineTrack> tracks;
  tracks.reserve(num_lines);
  for (int lid = 0; lid < num_lines; ++lid) {
    LineTrack track;
    track.lid = lid;
    for (int idx : obs_by_line[lid]) {
      const LineObservation& obs = data.line_obs[idx];
      if (obs.frame_id < 0 || obs.frame_id >= num_frames) continue;
      track.frames.push_back(obs.frame_id);
      track.coeffs.push_back(obs.l);
      track.uv0.push_back(obs.uv0);
      track.uv1.push_back(obs.uv1);
    }
    if (track.frames.size() >= 2) tracks.push_back(track);
  }
  if (tracks.empty()) return result;

  std::vector<Pose> poses = data.poses_init;
  const double L0 =
      (cameraCenter(poses[gauge_last]) - cameraCenter(poses[gauge_first]))
          .norm();
  if (!std::isfinite(L0) || L0 < 1e-9) return result;

  resetComputeErrorCounter();
  const auto start = std::chrono::high_resolution_clock::now();

  double lambda = options.lambda_init;
  double initial_chi2 = 0.0;
  bool have_initial = false;
  int iterations = 0;

  for (int it = 0; it < options.max_iterations; ++it) {
    ++iterations;
    if (!solveLines(poses, &tracks, data.K, options.inner_method)) break;

    const double cost_current = computeCost(
        tracks, poses, data.K, options.use_huber, options.huber_delta_px,
        options.scale_constraint_weight, gauge_first, gauge_last, L0);
    if (!have_initial) {
      initial_chi2 = computeCost(
          tracks, poses, data.K, false, options.huber_delta_px,
          options.scale_constraint_weight, gauge_first, gauge_last, L0);
      have_initial = true;
    }

    std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>> H(
        num_frames, Matrix6d::Zero());
    std::vector<Vector6d, Eigen::aligned_allocator<Vector6d>> g(
        num_frames, Vector6d::Zero());

    for (const LineTrack& track : tracks) {
      if (!track.usable) continue;
      for (size_t k = 0; k < track.frames.size(); ++k) {
        const int frame = track.frames[k];
        const Pose& pose = poses[frame];
        const Eigen::Vector2d r =
            lineResidual(pose, track.uv0[k], track.uv1[k], track.d, track.q,
                         data.K);
        const double s = r.norm();
        const double weight =
            (options.use_huber && s > options.huber_delta_px)
                ? options.huber_delta_px / std::max(s, 1e-12)
                : 1.0;

        Eigen::Matrix<double, 2, 6> J;
        const double eps = 1e-6;
        for (int d = 0; d < 6; ++d) {
          Vector6d dp = Vector6d::Zero();
          Vector6d dm = Vector6d::Zero();
          dp[d] = eps;
          dm[d] = -eps;
          const Eigen::Vector2d rp = lineResidual(
              perturbPose(pose, dp), track.uv0[k], track.uv1[k], track.d,
              track.q, data.K);
          const Eigen::Vector2d rm = lineResidual(
              perturbPose(pose, dm), track.uv0[k], track.uv1[k], track.d,
              track.q, data.K);
          J.col(d) = (rp - rm) / (2.0 * eps);
        }
        H[frame] += weight * J.transpose() * J;
        g[frame] += weight * J.transpose() * r;
      }
    }

    // Scale gauge: |c_last - c_first| = L0.
    {
      const Eigen::Vector3d c_first = cameraCenter(poses[gauge_first]);
      const Eigen::Vector3d c_last = cameraCenter(poses[gauge_last]);
      const Eigen::Vector3d diff = c_last - c_first;
      const double norm = diff.norm();
      if (norm > 1e-12) {
        const double rg = norm - L0;
        Vector6d Jg = Vector6d::Zero();
        Jg.tail<3>() = diff / norm;
        H[gauge_last] += options.scale_constraint_weight * Jg * Jg.transpose();
        g[gauge_last] += options.scale_constraint_weight * Jg * rg;
      }
    }

    std::vector<Pose> trial = poses;
    double max_step = 0.0;
    for (int i = 0; i < num_frames; ++i) {
      if (i == gauge_first) continue;
      Matrix6d A = H[i];
      for (int d = 0; d < 6; ++d) A(d, d) += lambda * std::max(A(d, d), 1e-6);
      A.diagonal().array() += 1e-9;
      Eigen::LDLT<Matrix6d> ldlt(A);
      if (ldlt.info() != Eigen::Success) {
        A.diagonal().array() += 1e-6;
        ldlt.compute(A);
      }
      Vector6d delta = ldlt.solve(-g[i]);
      if (!delta.allFinite()) delta.setZero();
      max_step = std::max(max_step, delta.norm());
      trial[i] = perturbPose(poses[i], delta);
    }

    std::vector<Eigen::Vector3d> old_d(tracks.size());
    std::vector<Eigen::Vector3d> old_q(tracks.size());
    std::vector<bool> old_usable(tracks.size());
    for (size_t k = 0; k < tracks.size(); ++k) {
      old_d[k] = tracks[k].d;
      old_q[k] = tracks[k].q;
      old_usable[k] = tracks[k].usable;
    }

    if (!solveLines(trial, &tracks, data.K, options.inner_method)) {
      for (size_t k = 0; k < tracks.size(); ++k) {
        tracks[k].d = old_d[k];
        tracks[k].q = old_q[k];
        tracks[k].usable = old_usable[k];
      }
      lambda *= 10.0;
      continue;
    }

    const double cost_trial = computeCost(
        tracks, trial, data.K, options.use_huber, options.huber_delta_px,
        options.scale_constraint_weight, gauge_first, gauge_last, L0);

    if (cost_trial <= cost_current) {
      const double relative =
          std::abs(cost_current - cost_trial) / std::max(1.0, cost_current);
      poses = std::move(trial);
      lambda = std::max(lambda / 10.0, 1e-8);
      if (relative < options.cost_tol || max_step < options.step_tol) break;
    } else {
      for (size_t k = 0; k < tracks.size(); ++k) {
        tracks[k].d = old_d[k];
        tracks[k].q = old_q[k];
        tracks[k].usable = old_usable[k];
      }
      lambda *= 10.0;
    }
  }

  solveLines(poses, &tracks, data.K, options.inner_method);

  result.poses = poses;
  for (const LineTrack& track : tracks) {
    if (!track.usable) continue;
    result.line_dirs.push_back(track.d);
    result.line_closest.push_back(track.q);
    result.line_ids.push_back(track.lid);
  }

  const double final_chi2 =
      computeCost(tracks, poses, data.K, false, options.huber_delta_px,
                  options.scale_constraint_weight, gauge_first, gauge_last,
                  L0);

  const auto end = std::chrono::high_resolution_clock::now();
  result.initial_chi2 = initial_chi2;
  result.final_chi2 = final_chi2;
  result.time_ms =
      std::chrono::duration_cast<std::chrono::microseconds>(end - start)
          .count() /
      1000.0;
  result.iterations = iterations;
  size_t used_edges = 0;
  for (const LineTrack& track : tracks) {
    if (track.usable) used_edges += track.frames.size();
  }
  result.num_edges = used_edges;
  result.num_vertices = num_frames;
  result.graph_dimension = num_frames * 6;
  result.linear_system_dim = (num_frames - 1) * 6;
  result.num_fixed = 1;
  result.num_marginalized = 0;
  result.compute_error_calls = computeErrorCount();
  result.ok =
      !result.line_dirs.empty() && std::isfinite(result.final_chi2);
  return result;
}

PoseOnlyResult runLineUnweightedPoseOnly(const Dataset& data,
                                         const LineLsOptions& options) {
  LineLsOptions opts = options;
  opts.inner_method = LineInnerMethod::kUnweightedTwoStep;
  return runLinePoseOnly(data, opts);
}

PoseOnlyResult runLineWeightedPoseOnly(const Dataset& data,
                                       const LineLsOptions& options) {
  LineLsOptions opts = options;
  opts.inner_method = LineInnerMethod::kPairwiseWeighted;
  return runLinePoseOnly(data, opts);
}

}  // namespace pwmp
