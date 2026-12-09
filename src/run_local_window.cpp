// Sliding local-window optimization, mimicking AirSLAM's local map
// optimization (newest N frames, oldest frame fixed as the anchor, warm start
// from the previous window). All backends share the same window and data:
//   hand : the hand-written alternating pose-only solvers
//   g2o  : the g2o pose-only edges (EdgePoseOnlyPoint/Line)
//   ba   : the g2o BA baselines
#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "pwmp/ba.h"
#include "pwmp/dataset.h"
#include "pwmp/evaluator.h"
#include "pwmp/pose_only_fusion.h"
#include "pwmp/pose_only_g2o_solver.h"
#include "pwmp/pose_only_line.h"
#include "pwmp/pose_only_ls.h"
#include "pwmp/solver_common.h"
#include "pwmp/timing_report.h"

namespace {

bool makeDirectories(const std::string& dir) {
  if (dir.empty()) return false;
  std::string current;
  size_t i = 0;
  if (dir[0] == '/') {
    current = "/";
    i = 1;
  }
  while (i < dir.size()) {
    size_t j = dir.find('/', i);
    if (j == std::string::npos) j = dir.size();
    if (j == i) {
      i = j + 1;
      continue;
    }
    if (!current.empty() && current.back() != '/') current += '/';
    current += dir.substr(i, j - i);
    if (mkdir(current.c_str(), 0755) != 0 && errno != EEXIST) return false;
    i = j + 1;
  }
  return true;
}

bool writePoses(const std::string& path, const std::vector<pwmp::Pose>& poses) {
  std::ofstream ofs(path);
  if (!ofs) return false;
  ofs << std::setprecision(12);
  for (int i = 0; i < static_cast<int>(poses.size()); ++i) {
    const pwmp::Pose& p = poses[i];
    ofs << i;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) ofs << " " << p.R_cw(r, c);
    }
    ofs << " " << p.t_cw.x() << " " << p.t_cw.y() << " " << p.t_cw.z()
        << "\n";
  }
  return true;
}

std::vector<pwmp::Pose> freePoses(const std::vector<pwmp::Pose>& poses) {
  if (poses.size() <= 2) return {};
  return std::vector<pwmp::Pose>(poses.begin() + 1, poses.end() - 1);
}

double endToEndBaseline(const std::vector<pwmp::Pose>& poses) {
  if (poses.size() < 2) return 0.0;
  return (poses.back().cameraCenter() - poses.front().cameraCenter()).norm();
}

double scaleRatio(const std::vector<pwmp::Pose>& est,
                  const std::vector<pwmp::Pose>& gt) {
  const double gt_baseline = endToEndBaseline(gt);
  if (gt_baseline < 1e-12) return 0.0;
  return endToEndBaseline(est) / gt_baseline;
}

void printPoseMetrics(const char* tag, const pwmp::PoseMetrics& m) {
  std::cout << "  " << tag << " APE aligned/sim/unaligned: "
            << m.ape_aligned_rmse << " / " << m.ape_sim_aligned_rmse << " / "
            << m.ape_unaligned_rmse << " m, rot mean/max: " << m.rot_mean_deg
            << " / " << m.rot_max_deg << " deg\n";
}

void accumulateEdgeTiming(const pwmp::EdgeTiming& from, pwmp::EdgeTiming* to) {
  to->total_ms += from.total_ms;
  to->point_fwd_inner_ms += from.point_fwd_inner_ms;
  to->point_fwd_residual_ms += from.point_fwd_residual_ms;
  to->line_fwd_inner_ms += from.line_fwd_inner_ms;
  to->line_fwd_residual_ms += from.line_fwd_residual_ms;
  to->point_fwd_calls += from.point_fwd_calls;
  to->line_fwd_calls += from.line_fwd_calls;
  to->point_linearize_total_ms += from.point_linearize_total_ms;
  to->point_linearize_inner_ms += from.point_linearize_inner_ms;
  to->point_linearize_residual_ms += from.point_linearize_residual_ms;
  to->point_linearize_overhead_ms += from.point_linearize_overhead_ms;
  to->line_linearize_total_ms += from.line_linearize_total_ms;
  to->line_linearize_inner_ms += from.line_linearize_inner_ms;
  to->line_linearize_residual_ms += from.line_linearize_residual_ms;
  to->line_linearize_overhead_ms += from.line_linearize_overhead_ms;
  to->point_linearize_calls += from.point_linearize_calls;
  to->line_linearize_calls += from.line_linearize_calls;
  to->solve_ms += from.solve_ms;
}

enum class Method {
  kPointUnweighted,
  kPointWeighted,
  kLineUnweighted,
  kLineWeighted,
  kPointLineUnweighted,
  kPointLineWeighted,
};

enum class Solver { kHand, kPoseOnly, kBA };

bool parseMethod(const std::string& m, Method* method, std::string* display,
                 std::string* category) {
  // Feature-type-only aliases (weighting is irrelevant for BA).
  if (m == "point") {
    *method = Method::kPointUnweighted;
    *display = "Point local-window";
    return true;
  }
  if (m == "line") {
    *method = Method::kLineUnweighted;
    *display = "Line local-window";
    *category = "pose_line";
    return true;
  }
  if (m == "pointline") {
    *method = Method::kPointLineUnweighted;
    *display = "Point-line local-window";
    *category = "fusion";
    return true;
  }
  if (m == "point_unweighted") {
    *method = Method::kPointUnweighted;
    *display = "Point unweighted local-window";
    return true;
  }
  if (m == "point_weighted") {
    *method = Method::kPointWeighted;
    *display = "Point weighted local-window (PWMP)";
    return true;
  }
  if (m == "line_unweighted") {
    *method = Method::kLineUnweighted;
    *display = "Line unweighted local-window";
    *category = "pose_line";
    return true;
  }
  if (m == "line_weighted") {
    *method = Method::kLineWeighted;
    *display = "Line weighted local-window (PWMP)";
    *category = "pose_line";
    return true;
  }
  if (m == "pointline_unweighted") {
    *method = Method::kPointLineUnweighted;
    *display = "Point-line unweighted local-window";
    *category = "fusion";
    return true;
  }
  if (m == "pointline_weighted") {
    *method = Method::kPointLineWeighted;
    *display = "Point-line weighted local-window (PWMP)";
    *category = "fusion";
    return true;
  }
  return false;
}

bool methodUsesPoint(Method m) {
  return m != Method::kLineUnweighted && m != Method::kLineWeighted;
}
bool methodUsesLine(Method m) {
  return m == Method::kLineUnweighted || m == Method::kLineWeighted ||
         m == Method::kPointLineUnweighted || m == Method::kPointLineWeighted;
}
bool methodPointWeighted(Method m) {
  return m == Method::kPointWeighted || m == Method::kPointLineWeighted;
}
bool methodLineWeighted(Method m) {
  return m == Method::kLineWeighted || m == Method::kPointLineWeighted;
}

pwmp::Dataset makeWindowDataset(const pwmp::Dataset& data,
                                const std::vector<pwmp::Pose>& poses,
                                int start, int n) {
  pwmp::Dataset sub;
  sub.K = data.K;
  sub.poses_gt.assign(data.poses_gt.begin() + start,
                      data.poses_gt.begin() + start + n);
  sub.poses_init.assign(poses.begin() + start, poses.begin() + start + n);
  sub.points_gt = data.points_gt;
  sub.lines_gt = data.lines_gt;
  for (const auto& o : data.point_obs) {
    if (o.frame_id < start || o.frame_id >= start + n) continue;
    pwmp::PointObservation copy = o;
    copy.frame_id -= start;
    sub.point_obs.push_back(copy);
  }
  for (const auto& o : data.line_obs) {
    if (o.frame_id < start || o.frame_id >= start + n) continue;
    pwmp::LineObservation copy = o;
    copy.frame_id -= start;
    sub.line_obs.push_back(copy);
  }
  return sub;
}

pwmp::PoseOnlyResult fromBA(const pwmp::BAResult& b) {
  pwmp::PoseOnlyResult r;
  r.ok = b.ok;
  r.poses = b.poses;
  r.points = b.points;
  r.point_ids = b.point_ids;
  r.line_dirs = b.line_dirs;
  r.line_closest = b.line_closest;
  r.line_ids = b.line_ids;
  r.initial_chi2 = b.initial_chi2;
  r.final_chi2 = b.final_chi2;
  r.time_ms = b.time_ms;
  r.iterations = b.iterations;
  r.converged = b.converged;
  r.last_relative_change = b.last_relative_change;
  r.huber_clipped_fraction = b.huber_clipped_fraction;
  r.num_edges = b.num_edges;
  r.num_vertices = b.num_vertices;
  r.graph_dimension = b.graph_dimension;
  r.linear_system_dim = b.linear_system_dim;
  r.num_fixed = b.num_fixed;
  r.num_marginalized = b.num_marginalized;
  r.compute_error_calls = b.compute_error_calls;
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  std::string data_dir = "data/dataset";
  std::string out_dir;
  std::string method_name = "point_unweighted";
  std::string solver_name = "hand";
  std::string gauge_mode = "init";
  int local_window = 5;
  int stride = 1;
  int feature_window = 0;
  int max_iterations = -1;  // <0 = backend default (BA 20, others 100)
  bool use_past_observers = false;  // opt-in; biased in chained monocular windows
  bool use_huber = true;
  double huber_delta = pwmp::kHuberDeltaPx;
  double line_huber = -1.0;  // <0 = same as point
  double stop_rel_cost = pwmp::kDefaultStopRelCost;
  double point_info = 1.0;
  double line_info = 1.0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      std::cout
          << "用法: " << argv[0]
          << " --method point|line|pointline|point_unweighted|point_weighted|"
             "line_unweighted|line_weighted|pointline_unweighted|"
             "pointline_weighted (BA ignores the weighted suffix)"
             " [--solver hand|poseonly|ba] (g2o = alias for poseonly)"
             " [--data DIR] [--out DIR]"
             " [--local-window N] [--stride S] [--window W] [--max-iter N]"
             " (default max-iter: BA 20, others 100)"
             " [--no-huber] [--use-past-observers] [--gauge-mode init|gt]"
             " [--stop-tol X] [--line-huber X] [--point-info X]"
             " [--line-info X]"
             " [--huber-delta X] [--profile]\n";
      return 0;
    } else if (arg == "--data" && i + 1 < argc) {
      data_dir = argv[++i];
    } else if (arg == "--out" && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (arg == "--method" && i + 1 < argc) {
      method_name = argv[++i];
    } else if (arg == "--solver" && i + 1 < argc) {
      solver_name = argv[++i];
    } else if (arg == "--local-window" && i + 1 < argc) {
      local_window = std::stoi(argv[++i]);
    } else if (arg == "--stride" && i + 1 < argc) {
      stride = std::stoi(argv[++i]);
    } else if (arg == "--window" && i + 1 < argc) {
      feature_window = std::stoi(argv[++i]);
    } else if (arg == "--max-iter" && i + 1 < argc) {
      max_iterations = std::stoi(argv[++i]);
    } else if (arg == "--gauge-mode" && i + 1 < argc) {
      gauge_mode = argv[++i];
    } else if (arg == "--stop-tol" && i + 1 < argc) {
      stop_rel_cost = std::stod(argv[++i]);
    } else if (arg == "--huber-delta" && i + 1 < argc) {
      huber_delta = std::stod(argv[++i]);
    } else if (arg == "--line-huber" && i + 1 < argc) {
      line_huber = std::stod(argv[++i]);
    } else if (arg == "--point-info" && i + 1 < argc) {
      point_info = std::stod(argv[++i]);
    } else if (arg == "--line-info" && i + 1 < argc) {
      line_info = std::stod(argv[++i]);
    } else if (arg == "--no-huber") {
      use_huber = false;
    } else if (arg == "--use-past-observers") {
      use_past_observers = true;
    } else if (arg == "--no-past-observers") {
      use_past_observers = false;
    } else if (arg == "--profile") {
      setenv("PWMP_PROFILE", "1", 1);
    } else {
      std::cerr << "未知参数: " << arg << "\n";
      return 1;
    }
  }

  if (gauge_mode != "init" && gauge_mode != "gt") {
    std::cerr << "未知 --gauge-mode: " << gauge_mode << " (可选 init / gt)\n";
    return 1;
  }
  Solver solver;
  if (solver_name == "hand") {
    solver = Solver::kHand;
  } else if (solver_name == "poseonly" || solver_name == "g2o") {
    solver = Solver::kPoseOnly;
    solver_name = "poseonly";
  } else if (solver_name == "ba") {
    solver = Solver::kBA;
  } else {
    std::cerr << "未知 --solver: " << solver_name
              << " (可选 hand/poseonly/ba,g2o 是 poseonly 的别名)\n";
    return 1;
  }
  local_window = std::max(2, local_window);
  stride = std::max(1, stride);
  if (feature_window < 0) feature_window = 0;
  if (max_iterations < 0) {
    // BA over-iterates and diverges in a weakly-constrained 5-frame window;
    // pose-only needs more iterations to converge, especially for fusion.
    max_iterations = (solver == Solver::kBA) ? 20 : 100;
  }
  if (line_huber < 0.0) line_huber = huber_delta;

  Method method;
  std::string display;
  std::string category = "pose_point";
  if (!parseMethod(method_name, &method, &display, &category)) {
    std::cerr << "未知方法: " << method_name << "\n";
    return 1;
  }
  if (solver == Solver::kBA) {
    if (methodPointWeighted(method) || methodLineWeighted(method)) {
      std::cerr << "提示: BA 没有内层加权,weighted/unweighted 是同一个 BA\n";
    }
    if (methodUsesPoint(method) && methodUsesLine(method)) {
      method_name = "pointline";
      display = "BA Point-line local-window";
      category = "fusion";
    } else if (methodUsesLine(method)) {
      method_name = "line";
      display = "BA Line local-window";
      category = "pose_line";
    } else {
      method_name = "point";
      display = "BA Point local-window";
    }
  }
  if (out_dir.empty()) {
    out_dir = "results/local_window/" + solver_name + "_" + method_name;
  }

  pwmp::Dataset data;
  if (!pwmp::loadDataset(data_dir, &data)) {
    std::cerr << "读取数据失败: " << data_dir << "\n";
    return 1;
  }
  if (!makeDirectories(out_dir)) {
    std::cerr << "无法创建输出目录: " << out_dir << "\n";
    return 1;
  }

  const int num_frames = static_cast<int>(data.poses_gt.size());
  if (num_frames < 2) return 1;
  const int n = std::min(local_window, num_frames);

  std::vector<pwmp::Pose> poses = data.poses_init;

  pwmp::PointLsOptions point_opts;
  point_opts.max_iterations = max_iterations;
  point_opts.window = feature_window;
  point_opts.use_huber = use_huber;
  point_opts.huber_delta_px = huber_delta;
  point_opts.cost_tol = stop_rel_cost;
  point_opts.gauge_first = 0;
  point_opts.gauge_last = -1;

  pwmp::LineLsOptions line_opts;
  line_opts.max_iterations = max_iterations;
  line_opts.window = feature_window;
  line_opts.use_huber = use_huber;
  line_opts.huber_delta_px = huber_delta;
  line_opts.cost_tol = stop_rel_cost;
  line_opts.gauge_first = 0;
  line_opts.gauge_last = -1;

  pwmp::FusionLsOptions fusion_opts;
  fusion_opts.max_iterations = max_iterations;
  fusion_opts.window = feature_window;
  fusion_opts.use_huber = use_huber;
  fusion_opts.huber_delta_px = huber_delta;
  fusion_opts.cost_tol = stop_rel_cost;
  fusion_opts.gauge_first = 0;
  fusion_opts.gauge_last = -1;

  pwmp::BAOptions ba_opts;
  ba_opts.max_iterations = max_iterations;
  ba_opts.window = feature_window;
  ba_opts.use_huber = use_huber;
  ba_opts.point_huber_delta = huber_delta;
  ba_opts.line_huber_delta = line_huber;
  ba_opts.stop_rel_cost = stop_rel_cost;
  ba_opts.gauge_first = 0;
  ba_opts.gauge_last = -1;

  pwmp::PoseOnlyG2OOptions g2o_opts;
  g2o_opts.use_point = methodUsesPoint(method);
  g2o_opts.use_line = methodUsesLine(method);
  g2o_opts.point_weighted = methodPointWeighted(method);
  g2o_opts.line_weighted = methodLineWeighted(method);
  g2o_opts.window = feature_window;
  g2o_opts.max_iterations = max_iterations;
  g2o_opts.use_huber = use_huber;
  g2o_opts.huber_delta = huber_delta;
  g2o_opts.line_huber_delta = line_huber;
  g2o_opts.stop_rel_cost = stop_rel_cost;
  g2o_opts.point_information_scale = point_info;
  g2o_opts.line_information_scale = line_info;
  g2o_opts.gauge_first = 0;
  g2o_opts.gauge_last = -1;

  double total_ms = 0.0;
  size_t total_edges = 0;
  int total_iterations = 0;
  int num_windows = 0;
  int ok_windows = 0;
  pwmp::EdgeTiming total_timing;

  const auto all_start = std::chrono::high_resolution_clock::now();
  for (int start = 0; start + n <= num_frames; start += stride) {
    // The g2o pose-only backend also pulls in already-optimized past frames as
    // fixed observers, so the window is constrained from outside (AirSLAM-style).
    int sub_start = start;
    int sub_n = n;
    int window_offset = 0;
    if (solver == Solver::kPoseOnly && use_past_observers) {
      sub_start = 0;
      sub_n = start + n;
      window_offset = start;
    }

    pwmp::Dataset sub = makeWindowDataset(data, poses, sub_start, sub_n);
    double gt_l0 = -1.0;
    if (gauge_mode == "gt") {
      gt_l0 = (sub.poses_gt[window_offset + n - 1].cameraCenter() -
               sub.poses_gt[window_offset].cameraCenter())
                  .norm();
    }

    pwmp::PoseOnlyResult run;
    if (solver == Solver::kHand) {
      pwmp::PointLsOptions po = point_opts;
      pwmp::LineLsOptions lo = line_opts;
      pwmp::FusionLsOptions fo = fusion_opts;
      po.gauge_baseline = gt_l0;
      lo.gauge_baseline = gt_l0;
      fo.gauge_baseline = gt_l0;
      switch (method) {
        case Method::kPointUnweighted:
          run = pwmp::runPointUnweightedPoseOnly(sub, po);
          break;
        case Method::kPointWeighted:
          run = pwmp::runPointWeightedPoseOnly(sub, po);
          break;
        case Method::kLineUnweighted:
          run = pwmp::runLineUnweightedPoseOnly(sub, lo);
          break;
        case Method::kLineWeighted:
          run = pwmp::runLineWeightedPoseOnly(sub, lo);
          break;
        case Method::kPointLineUnweighted:
          fo.inner_method = pwmp::FusionInnerMethod::kUnweighted;
          run = pwmp::runPointLinePoseOnly(sub, fo);
          break;
        case Method::kPointLineWeighted:
          fo.inner_method = pwmp::FusionInnerMethod::kWeighted;
          run = pwmp::runPointLinePoseOnly(sub, fo);
          break;
      }
    } else if (solver == Solver::kPoseOnly) {
      pwmp::PoseOnlyG2OOptions o = g2o_opts;
      o.gauge_first = window_offset;
      o.gauge_last = window_offset + n - 1;
      o.gauge_baseline = gt_l0;
      o.fixed_frame_ids.clear();
      for (int i = 0; i < window_offset; ++i) o.fixed_frame_ids.push_back(i);
      run = pwmp::runPoseOnlyG2O(sub, o);
    } else {
      pwmp::BAOptions bo = ba_opts;
      bo.gauge_baseline = gt_l0;
      if (!methodUsesLine(method) && methodUsesPoint(method)) {
        run = fromBA(pwmp::runPointBA(sub, bo));
      } else if (!methodUsesPoint(method) && methodUsesLine(method)) {
        run = fromBA(pwmp::runLineBA(sub, bo));
      } else {
        run = fromBA(pwmp::runPointLineBA(sub, bo));
      }
    }

    ++num_windows;
    total_ms += run.time_ms;
    total_edges += run.num_edges;
    total_iterations += run.iterations;
    accumulateEdgeTiming(run.timing, &total_timing);
    if (!run.ok) continue;
    ++ok_windows;
    for (int i = 0; i < n; ++i) {
      poses[start + i] = run.poses[window_offset + i];
    }
  }
  const auto all_end = std::chrono::high_resolution_clock::now();
  const double wall_ms =
      std::chrono::duration_cast<std::chrono::microseconds>(all_end - all_start)
          .count() /
      1000.0;

  const pwmp::PoseMetrics pm = pwmp::evaluatePoses(poses, data.poses_gt);
  const pwmp::PoseMetrics pm_free = pwmp::evaluatePoses(
      freePoses(poses), freePoses(data.poses_gt));
  const pwmp::PoseMetrics init_pose =
      pwmp::evaluatePoses(data.poses_init, data.poses_gt);
  const pwmp::PoseMetrics init_free = pwmp::evaluatePoses(
      freePoses(data.poses_init), freePoses(data.poses_gt));

  std::ofstream summary(out_dir + "/summary.txt");
  summary << std::setprecision(10);
  summary << "method " << solver_name << " " << display << "\n";
  summary << "category " << category << "\n";
  summary << "solver " << solver_name << "\n";
  summary << "local_window " << n << "\n";
  summary << "stride " << stride << "\n";
  summary << "window " << feature_window << "\n";
  summary << "num_windows " << num_windows << "\n";
  summary << "ok_windows " << ok_windows << "\n";
  summary << "ok " << (ok_windows > 0 ? 1 : 0) << "\n";
  summary << "edges " << total_edges << "\n";
  summary << "iterations " << total_iterations << "\n";
  summary << "time_ms " << total_ms << "\n";
  summary << "wall_ms " << wall_ms << "\n";
  summary << "avg_window_ms "
          << (num_windows > 0 ? total_ms / num_windows : 0.0) << "\n";
  summary << "init_ape_aligned_rmse " << init_pose.ape_aligned_rmse << "\n";
  summary << "init_free_ape_aligned_rmse " << init_free.ape_aligned_rmse
          << "\n";
  summary << "init_rot_mean_deg " << init_pose.rot_mean_deg << "\n";
  summary << "ape_aligned_rmse " << pm.ape_aligned_rmse << "\n";
  summary << "ape_unaligned_rmse " << pm.ape_unaligned_rmse << "\n";
  summary << "free_ape_aligned_rmse " << pm_free.ape_aligned_rmse << "\n";
  summary << "rot_mean_deg " << pm.rot_mean_deg << "\n";
  summary << "free_rot_mean_deg " << pm_free.rot_mean_deg << "\n";
  summary << "scale_ratio " << scaleRatio(poses, data.poses_gt) << "\n";
  summary << "ape_sim_aligned_rmse " << pm.ape_sim_aligned_rmse << "\n";
  summary << "along_track_rmse " << pm.along_track_rmse << "\n";
  summary << "cross_track_rmse " << pm.cross_track_rmse << "\n";
  summary << "free_ape_sim_aligned_rmse " << pm_free.ape_sim_aligned_rmse
          << "\n";

  writePoses(out_dir + "/poses_est.txt", poses);

  std::cout << "========== " << solver_name << " " << display << " ==========\n";
  std::cout << "数据: " << data_dir << "  局部窗口 " << n << "  步长 " << stride
            << "  窗口数 " << num_windows << "  帧数 " << num_frames << "\n";
  std::cout << "初始位姿:\n";
  printPoseMetrics("init", init_pose);
  printPoseMetrics("init-free", init_free);
  std::cout << "\n[result]\n";
  std::cout << "  成功窗口 " << ok_windows << "/" << num_windows
            << ", 累计边 " << total_edges << ", 累计迭代 " << total_iterations
            << "\n";
  std::cout << "  总优化时间 " << total_ms << " ms, 墙钟 " << wall_ms
            << " ms, 平均每窗口 " << (total_ms / std::max(1, num_windows))
            << " ms\n";
  if (total_timing.total_ms > 0.0) {
    pwmp::printEdgeTimingReport(total_timing);
  }
  printPoseMetrics("pose", pm);
  printPoseMetrics("pose-free", pm_free);
  std::cout << "\n结果已保存到 " << out_dir << "\n";
  return ok_windows > 0 ? 0 : 1;
}
