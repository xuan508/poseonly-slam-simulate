#include "pwmp/pose_only_ls.h"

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

struct Track {
  int pid = -1;
  std::vector<int> frames;
  std::vector<Eigen::Vector2d> uvs;
  Eigen::Vector3d p = Eigen::Vector3d::Zero();
  bool usable = false;
};

Eigen::Vector3d cameraCenter(const Pose& pose) {
  return -pose.R_cw.transpose() * pose.t_cw;
}

Eigen::Vector3d pointResidual(const Pose& pose, const Eigen::Vector2d& uv,
                              const Eigen::Vector3d& P,
                              const CameraIntrinsics& K) {
  countComputeError();
  const Eigen::Vector3d m((uv.x() - K.cx) / K.fx,
                          (uv.y() - K.cy) / K.fy, 1.0);
  const Eigen::Vector3d d = (pose.R_cw.transpose() * m).normalized();
  const Eigen::Vector3d c = cameraCenter(pose);
  const Eigen::Vector3d delta = P - c;
  const double norm = delta.norm();
  if (norm < 1e-9) return Eigen::Vector3d::Zero();
  return K.fx * d.cross(delta) / norm;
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

bool solvePointPwmp(const std::vector<Pose>& poses, const Track& track,
                    const CameraIntrinsics& K, Eigen::Vector3d* P) {
  return triangulatePointPwmp(poses, track.frames, track.uvs, K, P);
}

bool solvePoints(const std::vector<Pose>& poses, std::vector<Track>* tracks,
                 const CameraIntrinsics& K, PointInnerMethod method) {
  bool any = false;
  for (Track& track : *tracks) {
    Eigen::Vector3d p;
    const bool ok =
        method == PointInnerMethod::kPwmpPairwise
            ? solvePointPwmp(poses, track, K, &p)
            : triangulatePoint(track.frames, track.uvs, poses, K, &p);
    if (ok) {
      track.p = p;
      track.usable = true;
      any = true;
    } else {
      track.usable = false;
    }
  }
  return any;
}

double computeCost(const std::vector<Track>& tracks,
                   const std::vector<Pose>& poses, const CameraIntrinsics& K,
                   bool robust, double huber_delta, double gauge_weight,
                   int gauge_first, int gauge_last, double L0) {
  double cost = 0.0;
  for (const Track& track : tracks) {
    if (!track.usable) continue;
    for (size_t k = 0; k < track.frames.size(); ++k) {
      const Eigen::Vector3d r = pointResidual(
          poses[track.frames[k]], track.uvs[k], track.p, K);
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

PoseOnlyResult runPointPoseOnly(const Dataset& data,
                                const PointLsOptions& options) {
  PoseOnlyResult result;
  const int num_frames = static_cast<int>(data.poses_init.size());
  const int num_points = static_cast<int>(data.points_gt.size());
  if (num_frames < 2 || num_points == 0) return result;

  const int gauge_first = options.gauge_first;
  const int gauge_last =
      options.gauge_last < 0 ? num_frames - 1 : options.gauge_last;
  if (gauge_first < 0 || gauge_first >= num_frames || gauge_last < 0 ||
      gauge_last >= num_frames || gauge_first == gauge_last) {
    return result;
  }

  std::vector<std::vector<int>> obs_by_point(num_points);
  for (int k = 0; k < static_cast<int>(data.point_obs.size()); ++k) {
    const int pid = data.point_obs[k].point_id;
    if (pid >= 0 && pid < num_points) obs_by_point[pid].push_back(k);
  }

  std::vector<Track> tracks;
  tracks.reserve(num_points);
  for (int pid = 0; pid < num_points; ++pid) {
    Track track;
    track.pid = pid;
    for (int idx : obs_by_point[pid]) {
      const PointObservation& obs = data.point_obs[idx];
      if (obs.frame_id < 0 || obs.frame_id >= num_frames) continue;
      track.frames.push_back(obs.frame_id);
      track.uvs.push_back(obs.uv);
    }
    if (track.frames.size() >= 2) {
      if (options.window > 0 &&
          static_cast<int>(track.frames.size()) > options.window) {
        const int k = static_cast<int>(track.frames.size());
        std::vector<Eigen::Vector3d> rays(k);
        for (int i = 0; i < k; ++i) {
          rays[i] = observationRay(data.poses_init[track.frames[i]],
                                   track.uvs[i], data.K);
        }
        const std::vector<int> sel = selectDiverseWindow(
            k, options.window,
            [&rays](int a, int b) { return rays[a].cross(rays[b]).norm(); });
        std::vector<int> nf;
        std::vector<Eigen::Vector2d> nu;
        nf.reserve(sel.size());
        nu.reserve(sel.size());
        for (int idx : sel) {
          nf.push_back(track.frames[idx]);
          nu.push_back(track.uvs[idx]);
        }
        track.frames.swap(nf);
        track.uvs.swap(nu);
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
  double final_chi2 = 0.0;
  bool have_initial = false;
  int iterations = 0;
  bool converged = false;
  double last_relative = 0.0;

  for (int it = 0; it < options.max_iterations; ++it) {
    ++iterations;
    if (!solvePoints(poses, &tracks, data.K, options.inner_method)) break;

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

    for (const Track& track : tracks) {
      if (!track.usable) continue;
      for (size_t k = 0; k < track.frames.size(); ++k) {
        const int frame = track.frames[k];
        const Pose& pose = poses[frame];
        const Eigen::Vector3d r =
            pointResidual(pose, track.uvs[k], track.p, data.K);
        const double s = r.norm();
        const double weight =
            (options.use_huber && s > options.huber_delta_px)
                ? options.huber_delta_px / std::max(s, 1e-12)
                : 1.0;

        Eigen::Matrix<double, 3, 6> J;
        const double eps = 1e-6;
        for (int d = 0; d < 6; ++d) {
          Vector6d dp = Vector6d::Zero();
          Vector6d dm = Vector6d::Zero();
          dp[d] = eps;
          dm[d] = -eps;
          const Eigen::Vector3d rp = pointResidual(
              perturbPose(pose, dp), track.uvs[k], track.p, data.K);
          const Eigen::Vector3d rm = pointResidual(
              perturbPose(pose, dm), track.uvs[k], track.p, data.K);
          J.col(d) = (rp - rm) / (2.0 * eps);
        }
        H[frame] += weight * J.transpose() * J;
        g[frame] += weight * J.transpose() * r;
      }
    }

    // 尺度规范：|c_last - c_first| = L0。只有 c_last 是自由的。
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

    std::vector<Eigen::Vector3d> old_p(tracks.size());
    std::vector<bool> old_usable(tracks.size());
    for (size_t k = 0; k < tracks.size(); ++k) {
      old_p[k] = tracks[k].p;
      old_usable[k] = tracks[k].usable;
    }

    if (!solvePoints(trial, &tracks, data.K, options.inner_method)) {
      for (size_t k = 0; k < tracks.size(); ++k) {
        tracks[k].p = old_p[k];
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
      // 硬最小规范：角残差代价具有尺度不变性，因此投影尺度不会改变已接受的
      // 代价值。
      projectScaleGauge(&poses, gauge_first, gauge_last, L0);
      lambda = std::max(lambda / 10.0, 1e-8);
      last_relative = relative;
      if (relative < options.cost_tol || max_step < options.step_tol) {
        converged = true;
        break;
      }
    } else {
      for (size_t k = 0; k < tracks.size(); ++k) {
        tracks[k].p = old_p[k];
        tracks[k].usable = old_usable[k];
      }
      lambda *= 10.0;
    }
  }

  // 在最终位姿上做最后一次内层点求解。
  solvePoints(poses, &tracks, data.K, options.inner_method);

  // 在最终估计处统计 Huber 截断情况（不计入 compute_error_calls）。
  const long long calls_before_probe = computeErrorCount();
  {
    int clipped = 0;
    int total = 0;
    for (const Track& track : tracks) {
      if (!track.usable) continue;
      for (size_t k = 0; k < track.frames.size(); ++k) {
        ++total;
        const double s = pointResidual(poses[track.frames[k]], track.uvs[k],
                                       track.p, data.K)
                             .norm();
        if (options.use_huber && s > options.huber_delta_px) ++clipped;
      }
    }
    result.huber_clipped_fraction =
        total > 0 ? static_cast<double>(clipped) / total : 0.0;
  }

  result.poses = poses;
  for (const Track& track : tracks) {
    if (!track.usable) continue;
    result.points.push_back(track.p);
    result.point_ids.push_back(track.pid);
  }

  final_chi2 = computeCost(
      tracks, poses, data.K, false, options.huber_delta_px,
      options.scale_constraint_weight, gauge_first, gauge_last, L0);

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
  for (const Track& track : tracks) {
    if (track.usable) used_edges += track.frames.size();
  }
  result.num_edges = used_edges;
  result.num_vertices = num_frames;
  result.graph_dimension = num_frames * 6;
  result.linear_system_dim = (num_frames - 1) * 6;
  result.num_fixed = 1;
  result.num_marginalized = 0;
  result.compute_error_calls = calls_before_probe;
  result.ok = !result.points.empty() && std::isfinite(result.final_chi2);
  return result;
}

PoseOnlyResult runPointUnweightedPoseOnly(const Dataset& data,
                                          const PointLsOptions& options) {
  PointLsOptions opts = options;
  opts.inner_method = PointInnerMethod::kUnweightedLS;
  return runPointPoseOnly(data, opts);
}

PoseOnlyResult runPointWeightedPoseOnly(const Dataset& data,
                                        const PointLsOptions& options) {
  PointLsOptions opts = options;
  opts.inner_method = PointInnerMethod::kPwmpPairwise;
  return runPointPoseOnly(data, opts);
}

}  // namespace pwmp
