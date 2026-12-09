#include "pwmp/pose_only.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

#include <g2o/core/block_solver.h>
#include <g2o/core/optimization_algorithm_levenberg.h>
#include <g2o/core/robust_kernel_impl.h>
#include <g2o/solvers/eigen/linear_solver_eigen.h>

#include "g2o_optimization/edge_project_point.h"
#include "g2o_optimization/vertex_vi_pose.h"
#include "pwmp/compute_counter.h"
#include "pwmp/g2o_scale.h"
#include "pwmp/solver_common.h"

namespace pwmp {
namespace {

struct PointPlan {
  int obs_b = -1;
  int obs_f = -1;
  std::vector<int> obs_i;
};

Eigen::Vector3d normalizedPoint(const Eigen::Vector2d& uv,
                                const CameraIntrinsics& K) {
  return Eigen::Vector3d((uv.x() - K.cx) / K.fx,
                         (uv.y() - K.cy) / K.fy, 1.0);
}

Eigen::Vector3d worldRay(const Eigen::Vector2d& uv, const CameraIntrinsics& K,
                         const Pose& pose) {
  return (pose.R_cw.transpose() * normalizedPoint(uv, K)).normalized();
}

bool reconstructPoint(const Eigen::Vector2d& uv_b,
                      const Eigen::Vector2d& uv_f, const Pose& pose_b,
                      const Pose& pose_f, const CameraIntrinsics& K,
                      Eigen::Vector3d* point) {
  const Eigen::Vector3d X_b = normalizedPoint(uv_b, K);
  const Eigen::Vector3d X_f = normalizedPoint(uv_f, K);
  const Eigen::Matrix3d R_bf = pose_f.R_cw * pose_b.R_cw.transpose();
  const Eigen::Vector3d t_bf = pose_f.t_cw - R_bf * pose_b.t_cw;
  const double lambda = t_bf.cross(X_f).norm();
  const double theta = X_f.cross(R_bf * X_b).norm();
  if (theta < 1e-12) return false;
  const double depth = lambda / theta;
  if (!std::isfinite(depth) || depth <= 0.0) return false;
  const Eigen::Vector3d camera_b = -pose_b.R_cw.transpose() * pose_b.t_cw;
  const Eigen::Vector3d p_world =
      camera_b + depth * (pose_b.R_cw.transpose() * X_b);
  if (!p_world.allFinite()) return false;
  *point = p_world;
  return true;
}

}  // namespace

PoseOnlyResult runOriginalThreeFramePoseOnly(const Dataset& data,
                                             const PoseOnlyOptions& options) {
  PoseOnlyResult result;
  const int num_frames = static_cast<int>(data.poses_init.size());
  if (num_frames < 3) return result;
  const int num_points = static_cast<int>(data.points_gt.size());

  std::vector<std::vector<int>> obs_by_point(num_points);
  for (int k = 0; k < static_cast<int>(data.point_obs.size()); ++k) {
    const int pid = data.point_obs[k].point_id;
    if (pid >= 0 && pid < num_points) obs_by_point[pid].push_back(k);
  }

  const double pi = std::acos(-1.0);
  const double min_parallax_rad = options.min_parallax_deg * pi / 180.0;
  std::vector<PointPlan> plans(num_points);
  for (int pid = 0; pid < num_points; ++pid) {
    std::vector<int> obs = obs_by_point[pid];
    obs.erase(std::remove_if(obs.begin(), obs.end(),
                             [&](int idx) {
                               const int f = data.point_obs[idx].frame_id;
                               return f < 0 || f >= num_frames;
                             }),
              obs.end());
    std::sort(obs.begin(), obs.end(), [&](int a, int b) {
      return data.point_obs[a].frame_id < data.point_obs[b].frame_id;
    });
    if (obs.size() < 3) continue;

    std::vector<Eigen::Vector3d> rays;
    rays.reserve(obs.size());
    for (int idx : obs) {
      rays.push_back(worldRay(data.point_obs[idx].uv, data.K,
                              data.poses_init[data.point_obs[idx].frame_id]));
    }

    size_t ib = 0;
    size_t jf = obs.size() - 1;
    if (options.base_selection == BaseFrameSelection::kMaxParallax) {
      double best = -1.0;
      for (size_t i = 0; i + 1 < obs.size(); ++i) {
        for (size_t j = i + 1; j < obs.size(); ++j) {
          const double score = rays[i].cross(rays[j]).norm();
          if (score > best) {
            best = score;
            ib = i;
            jf = j;
          }
        }
      }
    }

    const double sin_angle =
        std::min(1.0, std::max(0.0, rays[ib].cross(rays[jf]).norm()));
    const double angle = std::asin(sin_angle);
    if (angle < min_parallax_rad) continue;

    PointPlan& plan = plans[pid];
    plan.obs_b = obs[ib];
    plan.obs_f = obs[jf];
    for (size_t k = 0; k < obs.size(); ++k) {
      if (k != ib && k != jf) plan.obs_i.push_back(obs[k]);
    }
  }

  g2o::SparseOptimizer optimizer;
  auto linear_solver =
      g2o::make_unique<g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>>();
  auto* algorithm = new g2o::OptimizationAlgorithmLevenberg(
      g2o::make_unique<g2o::BlockSolverX>(std::move(linear_solver)));
  optimizer.setAlgorithm(algorithm);
  optimizer.setVerbose(false);

  const int gauge_first = options.gauge_first;
  const int gauge_last =
      options.gauge_last < 0 ? num_frames - 1 : options.gauge_last;
  if (gauge_first < 0 || gauge_first >= num_frames || gauge_last < 0 ||
      gauge_last >= num_frames || gauge_first == gauge_last) {
    return result;
  }

  std::vector<VertexVIPose*> pose_vertices(num_frames, nullptr);
  for (int i = 0; i < num_frames; ++i) {
    auto* v = new VertexVIPose();
    VIPose vi;
    vi.SetParam(data.poses_init[i].R_cw, data.poses_init[i].t_cw,
                Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    v->setEstimate(vi);
    v->setId(i);
    v->setFixed(i == gauge_first);
    optimizer.addVertex(v);
    pose_vertices[i] = v;
  }

  {
    const Eigen::Vector3d c_first =
        -data.poses_init[gauge_first].R_cw.transpose() *
        data.poses_init[gauge_first].t_cw;
    const Eigen::Vector3d c_last =
        -data.poses_init[gauge_last].R_cw.transpose() *
        data.poses_init[gauge_last].t_cw;
    const double L0 = options.gauge_baseline > 0.0
                          ? options.gauge_baseline
                          : (c_last - c_first).norm();
    if (!std::isfinite(L0) || L0 < 1e-9) return result;
    auto* scale_edge = new pwmp::EdgeScaleBaseline();
    scale_edge->setVertex(0, pose_vertices[gauge_first]);
    scale_edge->setVertex(1, pose_vertices[gauge_last]);
    scale_edge->setMeasurement(L0);
    scale_edge->setInformation(Eigen::Matrix<double, 1, 1>::Constant(
        options.scale_constraint_weight));
    optimizer.addEdge(scale_edge);
  }

  std::vector<EdgeMultiFrameSE3ProjectPoint*> edges;
  std::vector<int> points_with_edges;
  for (int pid = 0; pid < num_points; ++pid) {
    const PointPlan& plan = plans[pid];
    if (plan.obs_b < 0 || plan.obs_f < 0 || plan.obs_i.empty()) continue;

    const PointObservation& o_b = data.point_obs[plan.obs_b];
    const PointObservation& o_f = data.point_obs[plan.obs_f];
    for (int idx_i : plan.obs_i) {
      const PointObservation& o_i = data.point_obs[idx_i];
      auto* e = new EdgeMultiFrameSE3ProjectPoint();
      e->setVertex(0, pose_vertices[o_b.frame_id]);
      e->setVertex(1, pose_vertices[o_f.frame_id]);
      e->setVertex(2, pose_vertices[o_i.frame_id]);
      e->keypoint_b_ = o_b.uv;
      e->keypoint_f_ = o_f.uv;
      e->keypoint_i_ = o_i.uv;
      e->setMeasurement(o_i.uv);
      e->setInformation(Eigen::Matrix2d::Identity());
      if (options.use_huber) {
        auto* rk = new g2o::RobustKernelHuber();
        rk->setDelta(options.huber_delta);
        e->setRobustKernel(rk);
      }
      e->fx = data.K.fx;
      e->fy = data.K.fy;
      e->cx = data.K.cx;
      e->cy = data.K.cy;
      optimizer.addEdge(e);
      edges.push_back(e);
    }
    points_with_edges.push_back(pid);
  }

  if (edges.empty()) return result;

  pwmp::resetComputeErrorCounter();
  optimizer.initializeOptimization();
  for (auto* e : edges) e->computeError();
  double initial_chi2 = 0.0;
  for (auto* e : edges) initial_chi2 += e->chi2();

  const auto start = std::chrono::high_resolution_clock::now();
  int iterations = 0;
  bool converged = false;
  double last_relative = 0.0;
  auto chi2_of_edges = [&edges]() {
    double sum = 0.0;
    for (auto* e : edges) {
      e->computeError();
      sum += e->chi2();
    }
    return sum;
  };
  try {
    iterations = runG2oWithStopRule(&optimizer, options.max_iterations,
                                    options.stop_rel_cost, chi2_of_edges,
                                    &converged, &last_relative);
  } catch (const std::exception& e) {
    std::cerr << "three-frame pose-only failed: " << e.what() << std::endl;
    return result;
  }
  const auto end = std::chrono::high_resolution_clock::now();
  const double time_ms =
      std::chrono::duration_cast<std::chrono::microseconds>(end - start)
          .count() /
      1000.0;

  result.poses.resize(num_frames);
  for (int i = 0; i < num_frames; ++i) {
    const VIPose& vi = pose_vertices[i]->estimate();
    result.poses[i].R_cw = vi.Rcw;
    result.poses[i].t_cw = vi.tcw;
  }

  // 用每个点自身的 B/F 帧对重建隐式 3D 点。
  for (int pid : points_with_edges) {
    const PointPlan& plan = plans[pid];
    if (plan.obs_b < 0 || plan.obs_f < 0) continue;
    const PointObservation& o_b = data.point_obs[plan.obs_b];
    const PointObservation& o_f = data.point_obs[plan.obs_f];
    Eigen::Vector3d point;
    if (reconstructPoint(o_b.uv, o_f.uv, result.poses[o_b.frame_id],
                         result.poses[o_f.frame_id], data.K, &point)) {
      result.points.push_back(point);
      result.point_ids.push_back(pid);
    }
  }

  // 在最终估计处统计 Huber 截断情况（不计入 compute_error_calls）。
  const long long calls_before_probe = computeErrorCount();
  {
    int clipped = 0;
    for (auto* e : edges) {
      e->computeError();
      if (options.use_huber && e->error().norm() > options.huber_delta) {
        ++clipped;
      }
    }
    result.huber_clipped_fraction =
        edges.empty() ? 0.0
                      : static_cast<double>(clipped) / edges.size();
  }

  int graph_dim = 0;
  int linear_dim = 0;
  int fixed_count = 0;
  int marginalized_count = 0;
  for (const auto& kv : optimizer.vertices()) {
    auto* v = static_cast<g2o::OptimizableGraph::Vertex*>(kv.second);
    graph_dim += v->dimension();
    if (v->fixed()) ++fixed_count;
    if (v->marginalized()) ++marginalized_count;
    if (!v->fixed() && !v->marginalized()) linear_dim += v->dimension();
  }

  result.initial_chi2 = initial_chi2;
  result.final_chi2 = optimizer.chi2();
  result.time_ms = time_ms;
  result.iterations = iterations;
  result.converged = converged;
  result.last_relative_change = last_relative;
  result.num_edges = edges.size();
  result.num_vertices = static_cast<int>(optimizer.vertices().size());
  result.graph_dimension = graph_dim;
  result.linear_system_dim = linear_dim;
  result.num_fixed = fixed_count;
  result.num_marginalized = marginalized_count;
  result.compute_error_calls =
      calls_before_probe -
      static_cast<long long>(iterations + 1) *
          static_cast<long long>(edges.size());
  result.ok = true;
  return result;
}

}  // namespace pwmp
