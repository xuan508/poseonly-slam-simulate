#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "pwmp/dataset.h"
#include "pwmp/evaluator.h"
#include "pwmp/pose_only_g2o_solver.h"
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

bool writePoints(const std::string& path,
                 const std::vector<Eigen::Vector3d>& points,
                 const std::vector<int>& ids) {
  std::ofstream ofs(path);
  if (!ofs) return false;
  ofs << std::setprecision(12);
  for (size_t i = 0; i < points.size(); ++i) {
    ofs << ids[i] << " " << points[i].x() << " " << points[i].y() << " "
        << points[i].z() << "\n";
  }
  return true;
}

bool writeLines(const std::string& path,
                const std::vector<Eigen::Vector3d>& dirs,
                const std::vector<Eigen::Vector3d>& closest,
                const std::vector<int>& ids) {
  std::ofstream ofs(path);
  if (!ofs) return false;
  ofs << std::setprecision(12);
  for (size_t i = 0; i < dirs.size(); ++i) {
    ofs << ids[i] << " " << closest[i].x() << " " << closest[i].y() << " "
        << closest[i].z() << " " << dirs[i].x() << " " << dirs[i].y() << " "
        << dirs[i].z() << "\n";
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


struct MethodSpec {
  bool use_point = true;
  bool use_line = false;
  bool point_weighted = false;
  bool line_weighted = false;
  std::string display;
  std::string category = "pose_point";
};

bool parseMethod(const std::string& m, MethodSpec* spec) {
  if (m == "point_unweighted") {
    spec->display = "Point unweighted pose-only (g2o)";
    return true;
  }
  if (m == "point_weighted") {
    spec->point_weighted = true;
    spec->display = "Point weighted pose-only (g2o)";
    return true;
  }
  if (m == "line_unweighted") {
    spec->use_point = false;
    spec->use_line = true;
    spec->category = "pose_line";
    spec->display = "Line unweighted pose-only (g2o)";
    return true;
  }
  if (m == "line_weighted") {
    spec->use_point = false;
    spec->use_line = true;
    spec->line_weighted = true;
    spec->category = "pose_line";
    spec->display = "Line weighted pose-only (g2o)";
    return true;
  }
  if (m == "pointline_unweighted") {
    spec->use_line = true;
    spec->category = "fusion";
    spec->display = "Point-line unweighted pose-only (g2o)";
    return true;
  }
  if (m == "pointline_weighted") {
    spec->use_line = true;
    spec->point_weighted = true;
    spec->line_weighted = true;
    spec->category = "fusion";
    spec->display = "Point-line weighted pose-only (g2o)";
    return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  std::string data_dir = "data/dataset";
  std::string out_dir;
  std::string method = "point_unweighted";
  std::string gauge_mode = "init";
  int window = 0;  // 0 = all observations (global baseline)
  int max_iterations = pwmp::kDefaultMaxIterations;
  bool use_huber = true;
  double huber_delta = pwmp::kHuberDeltaPx;
  double line_huber = -1.0;  // <0 = same as point
  double point_info = 1.0;
  double line_info = 1.0;
  double stop_rel_cost = pwmp::kDefaultStopRelCost;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      std::cout
          << "用法: " << argv[0]
          << " [--method point_unweighted|point_weighted|line_unweighted|"
             "line_weighted|pointline_unweighted|pointline_weighted]"
             " [--data DIR] [--out DIR] [--window W] [--max-iter N]"
             " [--no-huber] [--gauge-mode init|gt] [--stop-tol X]"
             " [--huber-delta X] [--line-huber X] [--point-info X]"
             " [--line-info X] [--profile]\n";
      return 0;
    } else if (arg == "--data" && i + 1 < argc) {
      data_dir = argv[++i];
    } else if (arg == "--out" && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (arg == "--method" && i + 1 < argc) {
      method = argv[++i];
    } else if (arg == "--window" && i + 1 < argc) {
      window = std::stoi(argv[++i]);
      if (window < 0) window = 0;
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

  MethodSpec spec;
  if (!parseMethod(method, &spec)) {
    std::cerr << "未知方法: " << method << "\n";
    return 1;
  }
  if (out_dir.empty()) out_dir = "results/pose_only_g2o/" + method;

  pwmp::Dataset data;
  if (!pwmp::loadDataset(data_dir, &data)) {
    std::cerr << "读取数据失败: " << data_dir << "\n";
    return 1;
  }
  if (!makeDirectories(out_dir)) {
    std::cerr << "无法创建输出目录: " << out_dir << "\n";
    return 1;
  }

  pwmp::PoseOnlyG2OOptions options;
  options.use_point = spec.use_point;
  options.use_line = spec.use_line;
  options.point_weighted = spec.point_weighted;
  options.line_weighted = spec.line_weighted;
  options.window = window;
  options.max_iterations = max_iterations;
  if (line_huber < 0.0) line_huber = huber_delta;
  options.use_huber = use_huber;
  options.huber_delta = huber_delta;
  options.line_huber_delta = line_huber;
  options.point_information_scale = point_info;
  options.line_information_scale = line_info;
  options.stop_rel_cost = stop_rel_cost;
  if (gauge_mode == "gt") {
    options.gauge_baseline = endToEndBaseline(data.poses_gt);
  }

  const pwmp::PoseOnlyResult result = pwmp::runPoseOnlyG2O(data, options);

  std::ofstream summary(out_dir + "/summary.txt");
  summary << std::setprecision(10);
  summary << "method " << spec.display << "\n";
  summary << "category " << spec.category << "\n";
  summary << "window " << window << "\n";

  const pwmp::PoseMetrics init_pose =
      pwmp::evaluatePoses(data.poses_init, data.poses_gt);
  const pwmp::PoseMetrics init_free = pwmp::evaluatePoses(
      freePoses(data.poses_init), freePoses(data.poses_gt));

  std::cout << "========== " << spec.display << " ==========\n";
  std::cout << "数据: " << data_dir << "  窗口 " << window << "  帧数 "
            << data.poses_gt.size() << "\n";
  std::cout << "初始位姿:\n";
  printPoseMetrics("init", init_pose);
  printPoseMetrics("init-free", init_free);

  if (!result.ok) {
    std::cout << "失败: 没有可用边或求解失败\n";
    summary << "ok 0\n";
    return 1;
  }

  const pwmp::PoseMetrics pm =
      pwmp::evaluatePoses(result.poses, data.poses_gt);
  const pwmp::PoseMetrics pm_free = pwmp::evaluatePoses(
      freePoses(result.poses), freePoses(data.poses_gt));
  const pwmp::PointMetrics ptm =
      pwmp::evaluatePoints(result.points, result.point_ids, data.points_gt);
  const pwmp::LineMetrics lm = pwmp::evaluateLines(
      result.line_dirs, result.line_closest, result.line_ids, data.lines_gt);

  summary << "ok 1\n";
  summary << "edges " << result.num_edges << "\n";
  summary << "iterations " << result.iterations << "\n";
  summary << "time_ms " << result.time_ms << "\n";
  summary << "initial_chi2 " << result.initial_chi2 << "\n";
  summary << "final_chi2 " << result.final_chi2 << "\n";
  summary << "num_vertices " << result.num_vertices << "\n";
  summary << "graph_dimension " << result.graph_dimension << "\n";
  summary << "linear_system_dim " << result.linear_system_dim << "\n";
  summary << "num_fixed " << result.num_fixed << "\n";
  summary << "num_marginalized " << result.num_marginalized << "\n";
  summary << "compute_error_calls " << result.compute_error_calls << "\n";
  summary << "init_ape_aligned_rmse " << init_pose.ape_aligned_rmse << "\n";
  summary << "init_free_ape_aligned_rmse " << init_free.ape_aligned_rmse
          << "\n";
  summary << "init_rot_mean_deg " << init_pose.rot_mean_deg << "\n";
  summary << "ape_aligned_rmse " << pm.ape_aligned_rmse << "\n";
  summary << "ape_unaligned_rmse " << pm.ape_unaligned_rmse << "\n";
  summary << "free_ape_aligned_rmse " << pm_free.ape_aligned_rmse << "\n";
  summary << "rot_mean_deg " << pm.rot_mean_deg << "\n";
  summary << "free_rot_mean_deg " << pm_free.rot_mean_deg << "\n";
  summary << "converged " << (result.converged ? 1 : 0) << "\n";
  summary << "last_relative_change " << result.last_relative_change << "\n";
  summary << "huber_clipped_fraction " << result.huber_clipped_fraction << "\n";
  summary << "scale_ratio " << scaleRatio(result.poses, data.poses_gt) << "\n";
  summary << "ape_sim_aligned_rmse " << pm.ape_sim_aligned_rmse << "\n";
  summary << "along_track_rmse " << pm.along_track_rmse << "\n";
  summary << "cross_track_rmse " << pm.cross_track_rmse << "\n";
  summary << "free_ape_sim_aligned_rmse " << pm_free.ape_sim_aligned_rmse
          << "\n";
  if (ptm.count > 0) {
    summary << "point_count " << ptm.count << "\n";
    summary << "point_rmse " << ptm.rmse << "\n";
    summary << "point_rmse_aligned " << ptm.rmse_aligned << "\n";
    summary << "point_max " << ptm.max << "\n";
  }
  if (lm.count > 0) {
    summary << "line_count " << lm.count << "\n";
    summary << "line_dir_mean_rad " << lm.dir_mean_rad << "\n";
    summary << "line_dir_max_rad " << lm.dir_max_rad << "\n";
    summary << "line_dist_mean_m " << lm.dist_mean_m << "\n";
    summary << "line_dist_max_m " << lm.dist_max_m << "\n";
  }

  writePoses(out_dir + "/poses_est.txt", result.poses);
  if (!result.points.empty()) {
    writePoints(out_dir + "/points_est.txt", result.points, result.point_ids);
  }
  if (!result.line_dirs.empty()) {
    writeLines(out_dir + "/lines_est.txt", result.line_dirs,
               result.line_closest, result.line_ids);
  }

  std::cout << "\n[result]\n";
  std::cout << "  边数 " << result.num_edges << ", 迭代 " << result.iterations
            << ", 时间 " << result.time_ms << " ms\n";
  std::cout << "  chi2: " << result.initial_chi2 << " -> "
            << result.final_chi2 << "\n";
  std::cout << "  变量 " << result.num_vertices << " (fixed "
            << result.num_fixed << ", marginalized " << result.num_marginalized
            << "), 图维度 " << result.graph_dimension << ", 线性系统 "
            << result.linear_system_dim << "\n";
  if (result.timing.total_ms > 0.0) {
    pwmp::printEdgeTimingReport(result.timing);
  }
  printPoseMetrics("pose", pm);
  printPoseMetrics("pose-free", pm_free);
  if (ptm.count > 0) {
    std::cout << "  点误差 mean/rmse/max: " << ptm.mean << " / " << ptm.rmse
              << " / " << ptm.max << " m (" << ptm.count << ")\n";
  }
  if (lm.count > 0) {
    std::cout << "  线方向误差 mean/max: " << lm.dir_mean_rad << " / "
              << lm.dir_max_rad << " rad\n";
    std::cout << "  线垂距误差 mean/max: " << lm.dist_mean_m << " / "
              << lm.dist_max_m << " m (" << lm.count << ")\n";
  }
  std::cout << "\n结果已保存到 " << out_dir << "\n";
  return 0;
}
