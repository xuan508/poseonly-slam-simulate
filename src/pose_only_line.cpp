#include "pwmp/pose_only_line.h"

#include <Eigen/Dense>
#include <Eigen/StdVector>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

#include "pwmp/compute_counter.h"
#include "pwmp/feature_window.h"
#include "pwmp/inner_solvers.h"
#include "pwmp/solver_common.h"
#include "pwmp/triangulation.h"

namespace pwmp {
namespace {

using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;

struct LineTrack {
  int lid = -1;
  std::vector<int> frames;
  std::vector<Eigen::Vector3d> coeffs;  // 观测到的图像直线 (a, b, c)
  std::vector<Eigen::Vector2d> uv0;
  std::vector<Eigen::Vector2d> uv1;
  Eigen::Vector3d d = Eigen::Vector3d::UnitZ();
  Eigen::Vector3d q = Eigen::Vector3d::Zero();
  bool usable = false;
};

Eigen::Vector3d cameraCenter(const Pose& pose) {
  return -pose.R_cw.transpose() * pose.t_cw;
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

bool solveLinePairwiseWeighted(const std::vector<Pose>& poses,
                               const LineTrack& track,
                               const CameraIntrinsics& K,
                               Eigen::Vector3d* d_out,
                               Eigen::Vector3d* q_out) {
  return triangulateLinePairwiseWeighted(poses, track.frames, track.coeffs, K,
                                         d_out, q_out);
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
          linePixelResidual(poses[track.frames[k]], track.uv0[k], track.uv1[k],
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
    if (track.frames.size() >= 2) {
      if (options.window > 0 &&
          static_cast<int>(track.frames.size()) > options.window) {
        const int k = static_cast<int>(track.frames.size());
        std::vector<Eigen::Vector3d> normals(k);
        for (int i = 0; i < k; ++i) {
          normals[i] = linePlaneNormal(data.poses_init[track.frames[i]],
                                       track.coeffs[i], data.K);
        }
        const std::vector<int> sel = selectDiverseWindow(
            k, options.window, [&normals](int a, int b) {
              return normals[a].cross(normals[b]).norm();
            });
        std::vector<int> nf;
        std::vector<Eigen::Vector3d> nc;
        std::vector<Eigen::Vector2d> n0, n1;
        nf.reserve(sel.size());
        nc.reserve(sel.size());
        n0.reserve(sel.size());
        n1.reserve(sel.size());
        for (int idx : sel) {
          nf.push_back(track.frames[idx]);
          nc.push_back(track.coeffs[idx]);
          n0.push_back(track.uv0[idx]);
          n1.push_back(track.uv1[idx]);
        }
        track.frames.swap(nf);
        track.coeffs.swap(nc);
        track.uv0.swap(n0);
        track.uv1.swap(n1);
      }
      tracks.push_back(track);
    }
  }
  if (tracks.empty()) return result;

  std::vector<Pose> poses = data.poses_init;
  const double L0 =
      options.gauge_baseline > 0.0
          ? options.gauge_baseline
          : (cameraCenter(poses[gauge_last]) - cameraCenter(poses[gauge_first]))
                .norm();
  if (!std::isfinite(L0) || L0 < 1e-9) return result;

  resetComputeErrorCounter();
  const auto start = std::chrono::high_resolution_clock::now();

  double lambda = options.lambda_init;
  double initial_chi2 = 0.0;
  bool have_initial = false;
  int iterations = 0;
  bool converged = false;
  double last_relative = 0.0;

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
            linePixelResidual(pose, track.uv0[k], track.uv1[k], track.d, track.q,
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
          const Eigen::Vector2d rp = linePixelResidual(
              perturbPose(pose, dp), track.uv0[k], track.uv1[k], track.d,
              track.q, data.K);
          const Eigen::Vector2d rm = linePixelResidual(
              perturbPose(pose, dm), track.uv0[k], track.uv1[k], track.d,
              track.q, data.K);
          J.col(d) = (rp - rm) / (2.0 * eps);
        }
        H[frame] += weight * J.transpose() * J;
        g[frame] += weight * J.transpose() * r;
      }
    }

    // 尺度规范：|c_last - c_first| = L0。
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
      projectScaleGauge(&poses, gauge_first, gauge_last, L0);
      lambda = std::max(lambda / 10.0, 1e-8);
      last_relative = relative;
      if (relative < options.cost_tol || max_step < options.step_tol) {
        converged = true;
        break;
      }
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

  // 在最终估计处统计 Huber 截断情况（不计入 compute_error_calls）。
  const long long calls_before_probe = computeErrorCount();
  {
    int clipped = 0;
    int total = 0;
    for (const LineTrack& track : tracks) {
      if (!track.usable) continue;
      for (size_t k = 0; k < track.frames.size(); ++k) {
        ++total;
        const double s = linePixelResidual(poses[track.frames[k]], track.uv0[k],
                                      track.uv1[k], track.d, track.q, data.K)
                             .norm();
        if (options.use_huber && s > options.huber_delta_px) ++clipped;
      }
    }
    result.huber_clipped_fraction =
        total > 0 ? static_cast<double>(clipped) / total : 0.0;
  }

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
  result.converged = converged;
  result.last_relative_change = last_relative;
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
  result.compute_error_calls = calls_before_probe;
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
