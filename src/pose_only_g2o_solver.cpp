#include "pwmp/pose_only_g2o_solver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

#include <g2o/core/block_solver.h>
#include <g2o/core/optimization_algorithm_levenberg.h>
#include <g2o/core/robust_kernel_impl.h>
#include <g2o/solvers/eigen/linear_solver_eigen.h>

#include "g2o_optimization/vertex_vi_pose.h"
#include "pwmp/compute_counter.h"
#include "pwmp/feature_window.h"
#include "pwmp/g2o_pose_only_edges.h"
#include "pwmp/g2o_scale.h"
#include "pwmp/inner_solvers.h"
#include "pwmp/solver_common.h"
#include "pwmp/timing.h"

namespace pwmp {
namespace {

struct PointObs {
  int frame = -1;
  Eigen::Vector2d uv = Eigen::Vector2d::Zero();
};

struct LineObs {
  int frame = -1;
  Eigen::Vector3d l = Eigen::Vector3d::Zero();
  Eigen::Vector2d uv0 = Eigen::Vector2d::Zero();
  Eigen::Vector2d uv1 = Eigen::Vector2d::Zero();
};

Eigen::Vector3d cameraCenter(const Pose& pose) {
  return -pose.R_cw.transpose() * pose.t_cw;
}

}  // namespace

PoseOnlyResult runPoseOnlyG2O(const Dataset& data,
                              const PoseOnlyG2OOptions& options) {
  PoseOnlyResult result;
  const int num_frames = static_cast<int>(data.poses_init.size());
  const int num_points = static_cast<int>(data.points_gt.size());
  const int num_lines = static_cast<int>(data.lines_gt.size());
  if (num_frames < 2) return result;

  const int gauge_first = options.gauge_first;
  const int gauge_last =
      options.gauge_last < 0 ? num_frames - 1 : options.gauge_last;
  if (gauge_first < 0 || gauge_first >= num_frames || gauge_last < 0 ||
      gauge_last >= num_frames || gauge_first == gauge_last) {
    return result;
  }
  const double L0 =
      options.gauge_baseline > 0.0
          ? options.gauge_baseline
          : (cameraCenter(data.poses_init[gauge_last]) -
             cameraCenter(data.poses_init[gauge_first]))
                .norm();
  if (!std::isfinite(L0) || L0 < 1e-9) return result;
  const double scale_target = L0;

  g2o::SparseOptimizer optimizer;
  auto linear_solver =
      g2o::make_unique<g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>>();
  auto* algorithm = new g2o::OptimizationAlgorithmLevenberg(
      g2o::make_unique<g2o::BlockSolverX>(std::move(linear_solver)));
  optimizer.setAlgorithm(algorithm);
  optimizer.setVerbose(false);

  std::vector<char> fixed_mask(num_frames, 0);
  fixed_mask[gauge_first] = 1;
  for (int id : options.fixed_frame_ids) {
    if (id >= 0 && id < num_frames) fixed_mask[id] = 1;
  }

  std::vector<VertexVIPose*> pose_vertices(num_frames, nullptr);
  for (int i = 0; i < num_frames; ++i) {
    auto* v = new VertexVIPose();
    VIPose vi;
    vi.SetParam(data.poses_init[i].R_cw, data.poses_init[i].t_cw,
                Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    v->setEstimate(vi);
    v->setId(i);
    v->setFixed(fixed_mask[i] != 0);
    optimizer.addVertex(v);
    pose_vertices[i] = v;
  }

  std::vector<g2o::OptimizableGraph::Edge*> all_edges;
  std::vector<g2o::OptimizableGraph::Edge*> feature_edges;
  size_t feature_edge_count = 0;

  {
    auto* scale_edge = new EdgeScaleBaseline();
    scale_edge->setVertex(0, pose_vertices[gauge_first]);
    scale_edge->setVertex(1, pose_vertices[gauge_last]);
    scale_edge->setMeasurement(scale_target);
    scale_edge->setInformation(
        Eigen::Matrix<double, 1, 1>::Constant(options.scale_constraint_weight));
    optimizer.addEdge(scale_edge);
    all_edges.push_back(scale_edge);
  }

  auto add_huber = [&](g2o::OptimizableGraph::Edge* e, double delta) {
    if (!options.use_huber) return;
    auto* rk = new g2o::RobustKernelHuber();
    rk->setDelta(delta);
    e->setRobustKernel(rk);
  };

  if (options.use_point && num_points > 0) {
    std::vector<std::vector<PointObs>> obs_by_point(num_points);
    for (const auto& o : data.point_obs) {
      if (o.point_id < 0 || o.point_id >= num_points) continue;
      if (o.frame_id < 0 || o.frame_id >= num_frames) continue;
      obs_by_point[o.point_id].push_back({o.frame_id, o.uv});
    }
    for (int pid = 0; pid < num_points; ++pid) {
      std::vector<PointObs>& obs = obs_by_point[pid];
      std::sort(obs.begin(), obs.end(),
                [](const PointObs& a, const PointObs& b) {
                  return a.frame < b.frame;
                });
      const int k = static_cast<int>(obs.size());
      if (k < 3) continue;
      const int W =
          options.window <= 0 ? k : std::min(options.window, k);
      std::vector<Eigen::Vector3d> rays(k);
      for (int i = 0; i < k; ++i) {
        rays[i] = observationRay(data.poses_init[obs[i].frame], obs[i].uv,
                                 data.K);
      }
      const std::vector<int> sel = selectDiverseWindow(
          k, W, [&rays](int a, int b) {
            return rays[a].cross(rays[b]).norm();
          });
      std::vector<Eigen::Vector2d> uvs;
      uvs.reserve(sel.size());
      auto* e = new EdgePoseOnlyPoint();
      e->resize(sel.size());
      for (size_t t = 0; t < sel.size(); ++t) {
        e->setVertex(t, pose_vertices[obs[sel[t]].frame]);
        uvs.push_back(obs[sel[t]].uv);
      }
      e->setData(uvs, data.K, options.point_weighted);
      const int dim = 3 * static_cast<int>(sel.size());
      e->setInformation(Eigen::MatrixXd::Identity(dim, dim) *
                        options.point_information_scale);
      add_huber(e, options.huber_delta);
      optimizer.addEdge(e);
      all_edges.push_back(e);
      feature_edges.push_back(e);
      ++feature_edge_count;
    }
  }

  if (options.use_line && num_lines > 0) {
    std::vector<std::vector<LineObs>> obs_by_line(num_lines);
    for (const auto& o : data.line_obs) {
      if (o.line_id < 0 || o.line_id >= num_lines) continue;
      if (o.frame_id < 0 || o.frame_id >= num_frames) continue;
      obs_by_line[o.line_id].push_back({o.frame_id, o.l, o.uv0, o.uv1});
    }
    for (int lid = 0; lid < num_lines; ++lid) {
      std::vector<LineObs>& obs = obs_by_line[lid];
      std::sort(obs.begin(), obs.end(),
                [](const LineObs& a, const LineObs& b) {
                  return a.frame < b.frame;
                });
      const int k = static_cast<int>(obs.size());
      if (k < 3) continue;
      const int W =
          options.window <= 0 ? k : std::min(options.window, k);
      std::vector<Eigen::Vector3d> normals(k);
      for (int i = 0; i < k; ++i) {
        normals[i] =
            linePlaneNormal(data.poses_init[obs[i].frame], obs[i].l, data.K);
      }
      const std::vector<int> sel = selectDiverseWindow(
          k, W, [&normals](int a, int b) {
            return normals[a].cross(normals[b]).norm();
          });
      std::vector<Eigen::Vector3d> lines;
      std::vector<Eigen::Vector2d> uv0, uv1;
      lines.reserve(sel.size());
      uv0.reserve(sel.size());
      uv1.reserve(sel.size());
      auto* e = new EdgePoseOnlyLine();
      e->resize(sel.size());
      for (size_t t = 0; t < sel.size(); ++t) {
        const int oi = sel[t];
        e->setVertex(t, pose_vertices[obs[oi].frame]);
        lines.push_back(obs[oi].l);
        uv0.push_back(obs[oi].uv0);
        uv1.push_back(obs[oi].uv1);
      }
      e->setData(lines, uv0, uv1, data.K, options.line_weighted);
      const int dim = 2 * static_cast<int>(sel.size());
      // AirSLAM 风格的逐线权重：观测少的线几乎被忽略；观测充分的线仍比点
      // 轻得多。
      const double line_scale = (k > 3) ? 0.1 : 0.001;
      e->setInformation(Eigen::MatrixXd::Identity(dim, dim) *
                        (line_scale * options.line_information_scale));
      add_huber(e, options.line_huber_delta);
      optimizer.addEdge(e);
      all_edges.push_back(e);
      feature_edges.push_back(e);
      ++feature_edge_count;
    }
  }

  if (feature_edge_count == 0) return result;

  resetComputeErrorCounter();
  optimizer.initializeOptimization();
  for (auto* e : all_edges) e->computeError();
  double initial_chi2 = 0.0;
  for (auto* e : all_edges) initial_chi2 += e->chi2();

  auto chi2_of_edges = [&all_edges]() {
    double sum = 0.0;
    for (auto* e : all_edges) {
      e->computeError();
      sum += e->chi2();
    }
    return sum;
  };

  resetEdgePhaseTiming();
  const auto start = std::chrono::high_resolution_clock::now();
  int iterations = 0;
  bool converged = false;
  double last_relative = 0.0;
  try {
    iterations = runG2oWithStopRule(&optimizer, options.max_iterations,
                                    options.stop_rel_cost, chi2_of_edges,
                                    &converged, &last_relative);
  } catch (const std::exception& e) {
    std::cerr << "g2o pose-only failed: " << e.what() << std::endl;
    return result;
  }
  const auto end = std::chrono::high_resolution_clock::now();
  const long long all_ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  const double time_ms = static_cast<double>(all_ns) / 1e6;

  if (edgeProfilingEnabled()) {
    const EdgePhaseTiming& t = edgePhaseTiming();
    const auto ms = [](long long ns) { return static_cast<double>(ns) / 1e6; };
    EdgeTiming& et = result.timing;
    et.total_ms = time_ms;
    et.point_fwd_inner_ms = ms(t.point_fwd_inner_ns);
    et.point_fwd_residual_ms = ms(t.point_fwd_residual_ns);
    et.line_fwd_inner_ms = ms(t.line_fwd_inner_ns);
    et.line_fwd_residual_ms = ms(t.line_fwd_residual_ns);
    et.point_fwd_calls = t.point_fwd_calls;
    et.line_fwd_calls = t.line_fwd_calls;
    et.point_linearize_total_ms = ms(t.point_linearize_ns);
    et.point_linearize_inner_ms = ms(t.point_jac_inner_ns);
    et.point_linearize_residual_ms = ms(t.point_jac_residual_ns);
    et.point_linearize_overhead_ms =
        std::max(0.0, ms(t.point_linearize_ns - t.point_jac_inner_ns -
                         t.point_jac_residual_ns));
    et.line_linearize_total_ms = ms(t.line_linearize_ns);
    et.line_linearize_inner_ms = ms(t.line_jac_inner_ns);
    et.line_linearize_residual_ms = ms(t.line_jac_residual_ns);
    et.line_linearize_overhead_ms =
        std::max(0.0, ms(t.line_linearize_ns - t.line_jac_inner_ns -
                         t.line_jac_residual_ns));
    et.point_linearize_calls = t.point_linearize_calls;
    et.line_linearize_calls = t.line_linearize_calls;
    const long long edge_ns =
        t.point_fwd_inner_ns + t.point_fwd_residual_ns + t.line_fwd_inner_ns +
        t.line_fwd_residual_ns + t.point_linearize_ns + t.line_linearize_ns;
    et.solve_ms = ms(std::max(0LL, all_ns - edge_ns));
  }

  std::vector<Pose> poses(num_frames);
  for (int i = 0; i < num_frames; ++i) {
    poses[i].R_cw = pose_vertices[i]->estimate().Rcw;
    poses[i].t_cw = pose_vertices[i]->estimate().tcw;
  }
  projectScaleGauge(&poses, gauge_first, gauge_last, scale_target);

  std::vector<Eigen::Vector3d> points;
  std::vector<int> point_ids;
  if (options.use_point) {
    for (int pid = 0; pid < num_points; ++pid) {
      std::vector<int> frames;
      std::vector<Eigen::Vector2d> uvs;
      for (const auto& o : data.point_obs) {
        if (o.point_id == pid && o.frame_id >= 0 && o.frame_id < num_frames) {
          frames.push_back(o.frame_id);
          uvs.push_back(o.uv);
        }
      }
      if (frames.size() < 2) continue;
      Eigen::Vector3d P;
      const bool ok =
          options.point_weighted
              ? triangulatePointPwmp(poses, frames, uvs, data.K, &P)
              : triangulatePointUnweighted(poses, frames, uvs, data.K, &P);
      if (!ok) continue;
      points.push_back(P);
      point_ids.push_back(pid);
    }
  }

  std::vector<Eigen::Vector3d> line_dirs, line_closest;
  std::vector<int> line_ids;
  if (options.use_line) {
    for (int lid = 0; lid < num_lines; ++lid) {
      std::vector<int> frames;
      std::vector<Eigen::Vector3d> lines;
      for (const auto& o : data.line_obs) {
        if (o.line_id == lid && o.frame_id >= 0 && o.frame_id < num_frames) {
          frames.push_back(o.frame_id);
          lines.push_back(o.l);
        }
      }
      if (frames.size() < 2) continue;
      Eigen::Vector3d d, q;
      const bool ok =
          options.line_weighted
              ? triangulateLinePairwiseWeighted(poses, frames, lines, data.K,
                                                &d, &q)
              : triangulateLineUnweighted(poses, frames, lines, data.K, &d,
                                          &q);
      if (!ok) continue;
      line_dirs.push_back(d);
      line_closest.push_back(q);
      line_ids.push_back(lid);
    }
  }

  const long long calls_before_probe = computeErrorCount();
  int clipped = 0;
  for (auto* e : feature_edges) {
    e->computeError();
    if (options.use_huber && std::sqrt(e->chi2()) > options.huber_delta) {
      ++clipped;
    }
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

  result.poses = std::move(poses);
  result.points = std::move(points);
  result.point_ids = std::move(point_ids);
  result.line_dirs = std::move(line_dirs);
  result.line_closest = std::move(line_closest);
  result.line_ids = std::move(line_ids);
  result.initial_chi2 = initial_chi2;
  result.final_chi2 = optimizer.chi2();
  result.time_ms = time_ms;
  result.iterations = iterations;
  result.converged = converged;
  result.last_relative_change = last_relative;
  result.huber_clipped_fraction =
      feature_edges.empty()
          ? 0.0
          : static_cast<double>(clipped) / feature_edges.size();
  result.num_edges = feature_edge_count;
  result.num_vertices = static_cast<int>(optimizer.vertices().size());
  result.graph_dimension = graph_dim;
  result.linear_system_dim = linear_dim;
  result.num_fixed = fixed_count;
  result.num_marginalized = marginalized_count;
  result.compute_error_calls =
      calls_before_probe -
      static_cast<long long>(iterations + 1) *
          static_cast<long long>(all_edges.size());
  result.ok = true;
  return result;
}

}  // namespace pwmp
