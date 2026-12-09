#include "pwmp/ba.h"

#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

#include <g2o/core/block_solver.h>
#include <g2o/core/optimization_algorithm_levenberg.h>
#include <g2o/core/robust_kernel_impl.h>
#include <g2o/solvers/eigen/linear_solver_eigen.h>
#include <g2o/types/slam3d/vertex_pointxyz.h>

#include "g2o_optimization/edge_project_point.h"
#include "g2o_optimization/vertex_vi_pose.h"
#include "pwmp/compute_counter.h"
#include "pwmp/g2o_line.h"
#include "pwmp/g2o_scale.h"
#include "pwmp/observation_window.h"
#include "pwmp/solver_common.h"
#include "pwmp/triangulation.h"

namespace pwmp {

BAResult runPointLineBA(const Dataset& data, const BAOptions& options) {
  BAResult result;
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
  if (options.window > 0) {
    for (auto& obs : point_obs) {
      obs = selectPointWindow(data, obs, options.window);
    }
    for (auto& obs : line_obs) {
      obs = selectLineWindow(data, obs, options.window);
    }
  }

  g2o::SparseOptimizer optimizer;
  auto linear_solver =
      g2o::make_unique<g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>>();
  auto* algorithm = new g2o::OptimizationAlgorithmLevenberg(
      g2o::make_unique<g2o::BlockSolverX>(std::move(linear_solver)));
  optimizer.setAlgorithm(algorithm);
  optimizer.setVerbose(false);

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
    auto* scale_edge = new EdgeScaleBaseline();
    scale_edge->setVertex(0, pose_vertices[gauge_first]);
    scale_edge->setVertex(1, pose_vertices[gauge_last]);
    scale_edge->setMeasurement(L0);
    scale_edge->setInformation(Eigen::Matrix<double, 1, 1>::Constant(
        options.scale_constraint_weight));
    optimizer.addEdge(scale_edge);
  }

  const int point_id_offset = num_frames;
  std::vector<g2o::VertexPointXYZ*> point_vertices(num_points, nullptr);
  result.point_ids.clear();
  result.points.clear();
  result.initial_point_ids.clear();
  result.initial_points.clear();
  for (int pid = 0; pid < num_points; ++pid) {
    if (point_obs[pid].size() < 2) continue;
    std::vector<int> frames;
    std::vector<Eigen::Vector2d> uvs;
    for (int idx : point_obs[pid]) {
      frames.push_back(data.point_obs[idx].frame_id);
      uvs.push_back(data.point_obs[idx].uv);
    }
    Eigen::Vector3d P;
    if (!triangulatePoint(frames, uvs, data.poses_init, data.K, &P)) continue;
    if (!P.allFinite()) continue;
    auto* v = new g2o::VertexPointXYZ();
    v->setEstimate(P);
    v->setId(point_id_offset + pid);
    v->setMarginalized(true);
    optimizer.addVertex(v);
    point_vertices[pid] = v;
    result.point_ids.push_back(pid);
    result.points.push_back(P);
    result.initial_point_ids.push_back(pid);
    result.initial_points.push_back(P);
  }

  std::vector<EdgeSE3ProjectPoint*> point_edges;
  for (int pid = 0; pid < num_points; ++pid) {
    if (point_vertices[pid] == nullptr) continue;
    for (int idx : point_obs[pid]) {
      const PointObservation& obs = data.point_obs[idx];
      if (obs.frame_id < 0 || obs.frame_id >= num_frames) continue;
      auto* e = new EdgeSE3ProjectPoint();
      e->setVertex(0, point_vertices[pid]);
      e->setVertex(1, pose_vertices[obs.frame_id]);
      e->setMeasurement(obs.uv);
      e->setInformation(Eigen::Matrix2d::Identity());
      if (options.use_huber) {
        auto* rk = new g2o::RobustKernelHuber();
        rk->setDelta(options.point_huber_delta);
        e->setRobustKernel(rk);
      }
      e->fx = data.K.fx;
      e->fy = data.K.fy;
      e->cx = data.K.cx;
      e->cy = data.K.cy;
      optimizer.addEdge(e);
      point_edges.push_back(e);
    }
  }

  const int line_id_offset = num_frames + num_points;
  std::vector<VertexLine*> line_vertices(num_lines, nullptr);
  result.line_ids.clear();
  result.line_dirs.clear();
  result.line_closest.clear();
  result.initial_line_ids.clear();
  result.initial_line_dirs.clear();
  result.initial_line_closest.clear();
  for (int lid = 0; lid < num_lines; ++lid) {
    if (line_obs[lid].size() < 2) continue;
    std::vector<int> frames;
    std::vector<Eigen::Vector3d> coeffs;
    for (int idx : line_obs[lid]) {
      frames.push_back(data.line_obs[idx].frame_id);
      coeffs.push_back(data.line_obs[idx].l);
    }
    Eigen::Vector3d d, q;
    if (!triangulateLine(frames, coeffs, data.poses_init, data.K, &d, &q)) {
      continue;
    }
    if (!d.allFinite() || !q.allFinite()) continue;
    auto* v = new VertexLine();
    LineState state;
    state.d = d;
    state.q = q;
    v->setEstimate(state);
    v->setId(line_id_offset + lid);
    v->setMarginalized(true);
    optimizer.addVertex(v);
    line_vertices[lid] = v;
    result.line_ids.push_back(lid);
    result.line_dirs.push_back(d);
    result.line_closest.push_back(q);
    result.initial_line_ids.push_back(lid);
    result.initial_line_dirs.push_back(d);
    result.initial_line_closest.push_back(q);
  }

  std::vector<EdgeLineProjection*> line_edges;
  for (int lid = 0; lid < num_lines; ++lid) {
    if (line_vertices[lid] == nullptr) continue;
    const double line_scale = line_obs[lid].size() > 3 ? 0.1 : 0.001;
    for (int idx : line_obs[lid]) {
      const LineObservation& obs = data.line_obs[idx];
      if (obs.frame_id < 0 || obs.frame_id >= num_frames) continue;
      auto* e = new EdgeLineProjection();
      e->setVertex(0, line_vertices[lid]);
      e->setVertex(1, pose_vertices[obs.frame_id]);
      e->setMeasurement(Eigen::Vector4d(obs.uv0.x(), obs.uv0.y(),
                                        obs.uv1.x(), obs.uv1.y()));
      e->setInformation(Eigen::Matrix2d::Identity() * line_scale);
      if (options.use_huber) {
        auto* rk = new g2o::RobustKernelHuber();
        rk->setDelta(options.line_huber_delta);
        e->setRobustKernel(rk);
      }
      e->fx = data.K.fx;
      e->fy = data.K.fy;
      e->cx = data.K.cx;
      e->cy = data.K.cy;
      optimizer.addEdge(e);
      line_edges.push_back(e);
    }
  }

  if (point_edges.empty() && line_edges.empty()) return result;

  resetComputeErrorCounter();
  optimizer.initializeOptimization();
  for (auto* e : point_edges) e->computeError();
  for (auto* e : line_edges) e->computeError();
  double initial_chi2 = 0.0;
  for (auto* e : point_edges) initial_chi2 += e->chi2();
  for (auto* e : line_edges) initial_chi2 += e->chi2();

  const auto start = std::chrono::high_resolution_clock::now();
  int iterations = 0;
  bool converged = false;
  double last_relative = 0.0;
  auto chi2_of_edges = [&point_edges, &line_edges]() {
    double sum = 0.0;
    for (auto* e : point_edges) {
      e->computeError();
      sum += e->chi2();
    }
    for (auto* e : line_edges) {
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
    std::cerr << "point-line BA failed: " << e.what() << std::endl;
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
  for (size_t i = 0; i < result.point_ids.size(); ++i) {
    result.points[i] = point_vertices[result.point_ids[i]]->estimate();
  }
  for (size_t i = 0; i < result.line_ids.size(); ++i) {
    const LineState& state = line_vertices[result.line_ids[i]]->estimate();
    result.line_dirs[i] = state.d;
    result.line_closest[i] = state.q;
  }

  // 在最终估计处统计 Huber 截断情况（不计入 compute_error_calls）。
  const long long calls_before_probe = computeErrorCount();
  {
    int clipped = 0;
    size_t total = 0;
    for (auto* e : point_edges) {
      e->computeError();
      ++total;
      if (options.use_huber && e->error().norm() > options.point_huber_delta) {
        ++clipped;
      }
    }
    for (auto* e : line_edges) {
      e->computeError();
      ++total;
      if (options.use_huber && e->error().norm() > options.line_huber_delta) {
        ++clipped;
      }
    }
    result.huber_clipped_fraction =
        total == 0 ? 0.0 : static_cast<double>(clipped) / total;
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
  result.num_edges = point_edges.size() + line_edges.size();
  result.num_vertices = static_cast<int>(optimizer.vertices().size());
  result.graph_dimension = graph_dim;
  result.linear_system_dim = linear_dim;
  result.num_fixed = fixed_count;
  result.num_marginalized = marginalized_count;
  result.compute_error_calls =
      calls_before_probe -
      static_cast<long long>(iterations + 1) *
          static_cast<long long>(point_edges.size() + line_edges.size());
  result.ok = true;
  return result;
}

}  // namespace pwmp
