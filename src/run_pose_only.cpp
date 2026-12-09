#include <sys/stat.h>
#include <sys/types.h>

#include <cerrno>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "pwmp/dataset.h"
#include "pwmp/evaluator.h"
#include "pwmp/pose_only.h"
#include "pwmp/pose_only_fusion.h"
#include "pwmp/pose_only_line.h"
#include "pwmp/pose_only_ls.h"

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

}  // namespace

int main(int argc, char** argv) {
  std::string data_dir = "data/dataset";
  std::string out_dir;
  std::string method = "original3frame";
  std::string gauge_mode = "init";
  pwmp::PoseOnlyOptions options;
  pwmp::PointLsOptions ls_options;
  pwmp::LineLsOptions line_options;
  pwmp::FusionLsOptions fusion_options;
  int window = 0;  // 0 = all observations (global baseline)

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      std::cout << "用法: " << argv[0]
                << " [--method original3frame|point_unweighted|point_weighted|line_unweighted|line_weighted|pointline_unweighted|pointline_weighted]"
                   " [--data DIR] [--out DIR] [--max-iter N] [--no-huber]"
                   " [--gauge-mode init|gt] [--stop-tol X] [--huber-delta X]"
                   " [--window W]\n";
      return 0;
    } else if (arg == "--data" && i + 1 < argc) {
      data_dir = argv[++i];
    } else if (arg == "--out" && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (arg == "--method" && i + 1 < argc) {
      method = argv[++i];
    } else if (arg == "--gauge-mode" && i + 1 < argc) {
      gauge_mode = argv[++i];
    } else if (arg == "--stop-tol" && i + 1 < argc) {
      const double value = std::stod(argv[++i]);
      options.stop_rel_cost = value;
      ls_options.cost_tol = value;
      line_options.cost_tol = value;
      fusion_options.cost_tol = value;
    } else if (arg == "--huber-delta" && i + 1 < argc) {
      const double delta = std::stod(argv[++i]);
      options.huber_delta = delta;
      ls_options.huber_delta_px = delta;
      line_options.huber_delta_px = delta;
      fusion_options.huber_delta_px = delta;
    } else if (arg == "--max-iter" && i + 1 < argc) {
      const int value = std::stoi(argv[++i]);
      options.max_iterations = value;
      ls_options.max_iterations = value;
      line_options.max_iterations = value;
      fusion_options.max_iterations = value;
    } else if (arg == "--window" && i + 1 < argc) {
      window = std::stoi(argv[++i]);
      if (window < 0) window = 0;
    } else if (arg == "--no-huber") {
      options.use_huber = false;
      ls_options.use_huber = false;
      line_options.use_huber = false;
      fusion_options.use_huber = false;
    } else {
      std::cerr << "未知参数: " << arg << "\n";
      return 1;
    }
  }

  if (gauge_mode != "init" && gauge_mode != "gt") {
    std::cerr << "未知 --gauge-mode: " << gauge_mode << " (可选 init / gt)\n";
    return 1;
  }

  ls_options.window = window;
  line_options.window = window;
  fusion_options.window = window;

  if (method != "original3frame" && method != "point_unweighted" &&
      method != "point_weighted" && method != "line_unweighted" &&
      method != "line_weighted" && method != "pointline_unweighted" &&
      method != "pointline_weighted") {
    std::cerr << "未知方法: " << method
              << " (可选 original3frame / point_unweighted / point_weighted / "
                 "line_unweighted / line_weighted / pointline_unweighted / "
                 "pointline_weighted)\n";
    return 1;
  }
  if (out_dir.empty()) out_dir = "results/pose_only/" + method;

  pwmp::Dataset data;
  if (!pwmp::loadDataset(data_dir, &data)) {
    std::cerr << "读取数据失败: " << data_dir << "\n";
    return 1;
  }
  if (!makeDirectories(out_dir)) {
    std::cerr << "无法创建输出目录: " << out_dir << "\n";
    return 1;
  }

  if (gauge_mode == "gt") {
    const double l0 = endToEndBaseline(data.poses_gt);
    options.gauge_baseline = l0;
    ls_options.gauge_baseline = l0;
    line_options.gauge_baseline = l0;
    fusion_options.gauge_baseline = l0;
  }

  const pwmp::PoseMetrics init_pose =
      pwmp::evaluatePoses(data.poses_init, data.poses_gt);
  const pwmp::PoseMetrics init_free = pwmp::evaluatePoses(
      freePoses(data.poses_init), freePoses(data.poses_gt));

  pwmp::PoseOnlyResult result;
  std::string method_display;
  std::string category = "pose_point";
  if (method == "original3frame") {
    result = pwmp::runOriginalThreeFramePoseOnly(data, options);
    method_display = "Original 3-frame pose-only";
  } else if (method == "point_unweighted") {
    result = pwmp::runPointUnweightedPoseOnly(data, ls_options);
    method_display = "Point unweighted pose-only";
  } else if (method == "point_weighted") {
    result = pwmp::runPointWeightedPoseOnly(data, ls_options);
    method_display = "Point weighted pose-only (PWMP)";
  } else if (method == "line_unweighted") {
    result = pwmp::runLineUnweightedPoseOnly(data, line_options);
    method_display = "Line unweighted pose-only";
    category = "pose_line";
  } else if (method == "line_weighted") {
    result = pwmp::runLineWeightedPoseOnly(data, line_options);
    method_display = "Line weighted pose-only (PWMP)";
    category = "pose_line";
  } else if (method == "pointline_unweighted") {
    pwmp::FusionLsOptions opts = fusion_options;
    opts.inner_method = pwmp::FusionInnerMethod::kUnweighted;
    result = pwmp::runPointLinePoseOnly(data, opts);
    method_display = "Point-line unweighted pose-only";
    category = "fusion";
  } else {
    pwmp::FusionLsOptions opts = fusion_options;
    opts.inner_method = pwmp::FusionInnerMethod::kWeighted;
    result = pwmp::runPointLinePoseOnly(data, opts);
    method_display = "Point-line weighted pose-only (PWMP)";
    category = "fusion";
  }

  std::ofstream summary(out_dir + "/summary.txt");
  summary << std::setprecision(10);
  summary << "method " << method_display << "\n";
  summary << "category " << category << "\n";
  summary << "window " << window << "\n";
  summary << "init_ape_aligned_rmse " << init_pose.ape_aligned_rmse << "\n";
  summary << "init_free_ape_aligned_rmse " << init_free.ape_aligned_rmse
          << "\n";
  summary << "init_rot_mean_deg " << init_pose.rot_mean_deg << "\n";

  std::cout << "========== " << method_display << " ==========\n";
  std::cout << "数据: " << data_dir << "  帧数 " << data.poses_gt.size()
            << "  点 " << data.points_gt.size() << "\n";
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

  std::cout << "\n[result]\n";
  std::cout << "  边数 " << result.num_edges << ", 迭代 " << result.iterations
            << ", 时间 " << result.time_ms << " ms\n";
  std::cout << "  chi2: " << result.initial_chi2 << " -> "
            << result.final_chi2 << "\n";
  std::cout << "  变量 " << result.num_vertices << " (fixed "
            << result.num_fixed << ", marginalized "
            << result.num_marginalized << "), 图维度 "
            << result.graph_dimension << ", 线性系统 "
            << result.linear_system_dim << ", computeError "
            << result.compute_error_calls << "\n";
  printPoseMetrics("pose", pm);
  printPoseMetrics("pose-free", pm_free);
  if (ptm.count > 0) {
    std::cout << "  点误差 mean/rmse/max: " << ptm.mean << " / " << ptm.rmse
              << " / " << ptm.max << " m (" << ptm.count
              << "); aligned rmse " << ptm.rmse_aligned << " m\n";
  }
  if (lm.count > 0) {
    std::cout << "  线方向误差 mean/max: " << lm.dir_mean_rad << " / "
              << lm.dir_max_rad << " rad\n";
    std::cout << "  线垂距误差 mean/max: " << lm.dist_mean_m << " / "
              << lm.dist_max_m << " m (" << lm.count << ")\n";
  }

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
  summary << "ape_aligned_rmse " << pm.ape_aligned_rmse << "\n";
  summary << "ape_unaligned_rmse " << pm.ape_unaligned_rmse << "\n";
  summary << "free_ape_aligned_rmse " << pm_free.ape_aligned_rmse << "\n";
  summary << "rot_mean_deg " << pm.rot_mean_deg << "\n";
  summary << "free_rot_mean_deg " << pm_free.rot_mean_deg << "\n";
  summary << "converged " << (result.converged ? 1 : 0) << "\n";
  summary << "stop_reason " << (result.converged ? "converged" : "max_iter")
          << "\n";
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
  std::cout << "\n结果已保存到 " << out_dir << "\n";
  return 0;
}
