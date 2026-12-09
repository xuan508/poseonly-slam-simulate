#include "pwmp/ba.h"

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
#include "pwmp/g2o_line.h"
#include "pwmp/g2o_scale.h"
#include "pwmp/observation_window.h"
#include "pwmp/solver_common.h"
#include "pwmp/triangulation.h"

namespace pwmp {

BAResult runLineBA(const Dataset& data, const BAOptions& options,
                   const std::vector<Eigen::Vector3d>* initial_dirs,
                   const std::vector<Eigen::Vector3d>* initial_closest) {
  BAResult result;
  const int num_frames = static_cast<int>(data.poses_init.size());
  const int num_lines = static_cast<int>(data.lines_gt.size());
  if (num_frames < 2 || num_lines == 0) return result;

  std::vector<std::vector<int>> obs_by_line(num_lines);
  for (int k = 0; k < static_cast<int>(data.line_obs.size()); ++k) {
    const int lid = data.line_obs[k].line_id;
    if (lid >= 0 && lid < num_lines) obs_by_line[lid].push_back(k);
  }
  if (options.window > 0) {
    for (auto& obs : obs_by_line) {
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

  std::vector<VertexLine*> line_vertices(num_lines, nullptr);
  result.line_ids.clear();
  result.line_dirs.clear();
  result.line_closest.clear();
  result.initial_line_ids.clear();
  result.initial_line_dirs.clear();
  result.initial_line_closest.clear();
  const int line_id_offset = num_frames;
  for (int lid = 0; lid < num_lines; ++lid) {
    if (obs_by_line[lid].size() < 2) continue;

    std::vector<int> frames;
    std::vector<Eigen::Vector3d> line_coeffs;
    frames.reserve(obs_by_line[lid].size());
    line_coeffs.reserve(obs_by_line[lid].size());
    for (int idx : obs_by_line[lid]) {
      frames.push_back(data.line_obs[idx].frame_id);
      line_coeffs.push_back(data.line_obs[idx].l);
    }

    Eigen::Vector3d d, q;
    if (initial_dirs != nullptr && initial_closest != nullptr &&
        initial_dirs->size() == data.lines_gt.size() &&
        initial_closest->size() == data.lines_gt.size()) {
      d = (*initial_dirs)[lid];
      q = (*initial_closest)[lid];
      if (d.norm() < 1e-12) continue;
      d.normalize();
      q -= q.dot(d) * d;
    } else if (!triangulateLine(frames, line_coeffs, data.poses_init, data.K,
                                &d, &q)) {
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

  std::vector<EdgeLineProjection*> edges;
  for (int lid = 0; lid < num_lines; ++lid) {
    if (line_vertices[lid] == nullptr) continue;
    const double line_scale = obs_by_line[lid].size() > 3 ? 0.1 : 0.001;
    for (int idx : obs_by_line[lid]) {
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
      edges.push_back(e);
    }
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
    std::cerr << "line BA failed: " << e.what() << std::endl;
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
  for (size_t i = 0; i < result.line_ids.size(); ++i) {
    const LineState& state = line_vertices[result.line_ids[i]]->estimate();
    result.line_dirs[i] = state.d;
    result.line_closest[i] = state.q;
  }

  // 在最终估计处统计 Huber 截断情况（不计入 compute_error_calls）。
  const long long calls_before_probe = computeErrorCount();
  {
    int clipped = 0;
    for (auto* e : edges) {
      e->computeError();
      if (options.use_huber && e->error().norm() > options.line_huber_delta) {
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
