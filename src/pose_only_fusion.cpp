#include "pwmp/pose_only_fusion.h"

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

struct PointTrack {
  int pid = -1;
  std::vector<int> frames;
  std::vector<Eigen::Vector2d> uvs;
  Eigen::Vector3d p = Eigen::Vector3d::Zero();
  bool usable = false;
};

struct LineTrack {
  int lid = -1;
  std::vector<int> frames;
  std::vector<Eigen::Vector3d> coeffs;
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

bool solvePointPwmp(const std::vector<Pose>& poses, const PointTrack& track,
                    const CameraIntrinsics& K, Eigen::Vector3d* P) {
  return triangulatePointPwmp(poses, track.frames, track.uvs, K, P);
}

bool solveLinePairwiseWeighted(const std::vector<Pose>& poses,
                               const LineTrack& track,
                               const CameraIntrinsics& K,
                               Eigen::Vector3d* d_out,
                               Eigen::Vector3d* q_out) {
  return triangulateLinePairwiseWeighted(poses, track.frames, track.coeffs, K,
                                         d_out, q_out);
}

bool solveFeatures(const std::vector<Pose>& poses,
                   std::vector<PointTrack>* points, std::vector<LineTrack>* lines,
                   const CameraIntrinsics& K, FusionInnerMethod method) {
  bool any = false;
  for (PointTrack& track : *points) {
    Eigen::Vector3d p;
    const bool ok =
        method == FusionInnerMethod::kWeighted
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
  for (LineTrack& track : *lines) {
    Eigen::Vector3d d, q;
    const bool ok =
        method == FusionInnerMethod::kWeighted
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

double computeCost(const std::vector<PointTrack>& points,
                   const std::vector<LineTrack>& lines,
                   const std::vector<Pose>& poses, const CameraIntrinsics& K,
                   bool robust, double huber_delta, double gauge_weight,
                   int gauge_first, int gauge_last, double L0) {
  double cost = 0.0;
  for (const PointTrack& track : points) {
    if (!track.usable) continue;
    for (size_t k = 0; k < track.frames.size(); ++k) {
      const double s =
          pointResidual(poses[track.frames[k]], track.uvs[k], track.p, K).norm();
      if (robust && s > huber_delta) {
        cost += 2.0 * huber_delta * s - huber_delta * huber_delta;
      } else {
        cost += s * s;
      }
    }
  }
  for (const LineTrack& track : lines) {
    if (!track.usable) continue;
    for (size_t k = 0; k < track.frames.size(); ++k) {
      const double s =
          linePixelResidual(poses[track.frames[k]], track.uv0[k], track.uv1[k],
                       track.d, track.q, K)
              .norm();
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

PoseOnlyResult runPointLinePoseOnly(const Dataset& data,
                                    const FusionLsOptions& options) {
  PoseOnlyResult result;
  const int num_frames = static_cast<int>(data.poses_init.size());
  const int num_points = static_cast<int>(data.points_gt.size());
  const int num_lines = static_cast<int>(data.lines_gt.size());
  if (num_frames < 2 || (num_points == 0 && num_lines == 0)) return result;

  const int gauge_first = options.gauge_first;
  const int gauge_last =
      options.gauge_last < 0 ? num_frames - 1 : options.gauge_last;
  if (gauge_first < 0 || gauge_first >= num_frames || gauge_last < 0 ||
      gauge_last >= num_frames || gauge_first == gauge_last) {
    return result;
  }

  std::vector<std::vector<int>> point_obs(num_points);
  for (int k = 0; k < static_cast<int>(data.point_obs.size()); ++k) {
    const int pid = data.point_obs[k].point_id;
    if (pid >= 0 && pid < num_points) point_obs[pid].push_back(k);
  }
  std::vector<std::vector<int>> line_obs(num_lines);
  for (int k = 0; k < static_cast<int>(data.line_obs.size()); ++k) {
    const int lid = data.line_obs[k].line_id;
    if (lid >= 0 && lid < num_lines) line_obs[lid].push_back(k);
  }

  std::vector<PointTrack> points;
  for (int pid = 0; pid < num_points; ++pid) {
    PointTrack track;
    track.pid = pid;
    for (int idx : point_obs[pid]) {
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
      points.push_back(track);
    }
  }
  std::vector<LineTrack> lines;
  for (int lid = 0; lid < num_lines; ++lid) {
    LineTrack track;
    track.lid = lid;
    for (int idx : line_obs[lid]) {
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
      lines.push_back(track);
    }
  }
  if (points.empty() && lines.empty()) return result;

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
    if (!solveFeatures(poses, &points, &lines, data.K, options.inner_method)) {
      break;
    }

    const double cost_current = computeCost(
        points, lines, poses, data.K, options.use_huber, options.huber_delta_px,
        options.scale_constraint_weight, gauge_first, gauge_last, L0);
    if (!have_initial) {
      initial_chi2 = computeCost(
          points, lines, poses, data.K, false, options.huber_delta_px,
          options.scale_constraint_weight, gauge_first, gauge_last, L0);
      have_initial = true;
    }

    std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>> H(
        num_frames, Matrix6d::Zero());
    std::vector<Vector6d, Eigen::aligned_allocator<Vector6d>> g(
        num_frames, Vector6d::Zero());

    for (const PointTrack& track : points) {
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

    for (const LineTrack& track : lines) {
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

    std::vector<Eigen::Vector3d> old_p(points.size());
    std::vector<bool> old_p_usable(points.size());
    for (size_t k = 0; k < points.size(); ++k) {
      old_p[k] = points[k].p;
      old_p_usable[k] = points[k].usable;
    }
    std::vector<Eigen::Vector3d> old_d(lines.size());
    std::vector<Eigen::Vector3d> old_q(lines.size());
    std::vector<bool> old_l_usable(lines.size());
    for (size_t k = 0; k < lines.size(); ++k) {
      old_d[k] = lines[k].d;
      old_q[k] = lines[k].q;
      old_l_usable[k] = lines[k].usable;
    }

    if (!solveFeatures(trial, &points, &lines, data.K,
                       options.inner_method)) {
      for (size_t k = 0; k < points.size(); ++k) {
        points[k].p = old_p[k];
        points[k].usable = old_p_usable[k];
      }
      for (size_t k = 0; k < lines.size(); ++k) {
        lines[k].d = old_d[k];
        lines[k].q = old_q[k];
        lines[k].usable = old_l_usable[k];
      }
      lambda *= 10.0;
      continue;
    }

    const double cost_trial = computeCost(
        points, lines, trial, data.K, options.use_huber,
        options.huber_delta_px, options.scale_constraint_weight, gauge_first,
        gauge_last, L0);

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
      for (size_t k = 0; k < points.size(); ++k) {
        points[k].p = old_p[k];
        points[k].usable = old_p_usable[k];
      }
      for (size_t k = 0; k < lines.size(); ++k) {
        lines[k].d = old_d[k];
        lines[k].q = old_q[k];
        lines[k].usable = old_l_usable[k];
      }
      lambda *= 10.0;
    }
  }

  solveFeatures(poses, &points, &lines, data.K, options.inner_method);

  // 在最终估计处统计 Huber 截断情况（不计入 compute_error_calls）。
  const long long calls_before_probe = computeErrorCount();
  {
    int clipped = 0;
    int total = 0;
    for (const PointTrack& track : points) {
      if (!track.usable) continue;
      for (size_t k = 0; k < track.frames.size(); ++k) {
        ++total;
        const double s =
            pointResidual(poses[track.frames[k]], track.uvs[k], track.p, data.K)
                .norm();
        if (options.use_huber && s > options.huber_delta_px) ++clipped;
      }
    }
    for (const LineTrack& track : lines) {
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
  for (const PointTrack& track : points) {
    if (!track.usable) continue;
    result.points.push_back(track.p);
    result.point_ids.push_back(track.pid);
  }
  for (const LineTrack& track : lines) {
    if (!track.usable) continue;
    result.line_dirs.push_back(track.d);
    result.line_closest.push_back(track.q);
    result.line_ids.push_back(track.lid);
  }

  result.initial_chi2 = initial_chi2;
  result.final_chi2 =
      computeCost(points, lines, poses, data.K, false, options.huber_delta_px,
                  options.scale_constraint_weight, gauge_first, gauge_last,
                  L0);

  const auto end = std::chrono::high_resolution_clock::now();
  result.time_ms =
      std::chrono::duration_cast<std::chrono::microseconds>(end - start)
          .count() /
      1000.0;
  result.iterations = iterations;
  result.converged = converged;
  result.last_relative_change = last_relative;
  size_t used_edges = 0;
  for (const PointTrack& track : points) {
    if (track.usable) used_edges += track.frames.size();
  }
  for (const LineTrack& track : lines) {
    if (track.usable) used_edges += track.frames.size();
  }
  result.num_edges = used_edges;
  result.num_vertices = num_frames;
  result.graph_dimension = num_frames * 6;
  result.linear_system_dim = (num_frames - 1) * 6;
  result.num_fixed = 1;
  result.num_marginalized = 0;
  result.compute_error_calls = calls_before_probe;
  result.ok = (!result.points.empty() || !result.line_dirs.empty()) &&
              std::isfinite(result.final_chi2);
  return result;
}

}  // namespace pwmp
