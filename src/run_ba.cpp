#include <sys/stat.h>
#include <sys/types.h>

#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "pwmp/ba.h"
#include "pwmp/dataset.h"
#include "pwmp/evaluator.h"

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

void printPoseMetrics(const char* tag, const pwmp::PoseMetrics& m) {
  std::cout << "  " << tag << " APE aligned/sim/unaligned: "
            << m.ape_aligned_rmse << " / " << m.ape_sim_aligned_rmse << " / "
            << m.ape_unaligned_rmse << " m, rot mean/max: " << m.rot_mean_deg
            << " / " << m.rot_max_deg << " deg\n";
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

void writeStopAndShape(std::ostream& os, const pwmp::BAResult& r,
                       const std::vector<pwmp::Pose>& gt,
                       const pwmp::PoseMetrics& pm,
                       const pwmp::PoseMetrics& pm_free) {
  os << "converged " << (r.converged ? 1 : 0) << "\n";
  os << "stop_reason " << (r.converged ? "converged" : "max_iter") << "\n";
  os << "last_relative_change " << r.last_relative_change << "\n";
  os << "huber_clipped_fraction " << r.huber_clipped_fraction << "\n";
  os << "scale_ratio " << scaleRatio(r.poses, gt) << "\n";
  os << "ape_sim_aligned_rmse " << pm.ape_sim_aligned_rmse << "\n";
  os << "along_track_rmse " << pm.along_track_rmse << "\n";
  os << "cross_track_rmse " << pm.cross_track_rmse << "\n";
  os << "free_ape_sim_aligned_rmse " << pm_free.ape_sim_aligned_rmse << "\n";
}

void printDiagnostics(const pwmp::BAResult& r) {
  std::cout << "  变量 " << r.num_vertices << " (fixed " << r.num_fixed
            << ", marginalized " << r.num_marginalized << "), 图维度 "
            << r.graph_dimension << ", 线性系统 " << r.linear_system_dim
            << ", computeError " << r.compute_error_calls << "\n";
}

void writeDiagnostics(std::ostream& os, const pwmp::BAResult& r) {
  os << "num_vertices " << r.num_vertices << "\n";
  os << "graph_dimension " << r.graph_dimension << "\n";
  os << "linear_system_dim " << r.linear_system_dim << "\n";
  os << "num_fixed " << r.num_fixed << "\n";
  os << "num_marginalized " << r.num_marginalized << "\n";
  os << "compute_error_calls " << r.compute_error_calls << "\n";
}

void runJointBA(const pwmp::Dataset& data, const pwmp::BAOptions& options,
                const std::string& out_dir, std::ostream& summary) {
  const pwmp::BAResult fusion_ba = pwmp::runPointLineBA(data, options);

  std::cout << "\n[Point-line BA]\n";
  summary << "\n[point_line_ba]\n";
  summary << "method Point-line BA\n";
  summary << "category fusion\n";
  if (!fusion_ba.ok) {
    std::cout << "  失败: 没有可用边或求解失败\n";
    summary << "ok 0\n";
    return;
  }

  const pwmp::PoseMetrics pm =
      pwmp::evaluatePoses(fusion_ba.poses, data.poses_gt);
  const pwmp::PoseMetrics pm_free = pwmp::evaluatePoses(
      freePoses(fusion_ba.poses), freePoses(data.poses_gt));
  const pwmp::PointMetrics ptm = pwmp::evaluatePoints(
      fusion_ba.points, fusion_ba.point_ids, data.points_gt);
  const pwmp::PointMetrics ptm_init = pwmp::evaluatePoints(
      fusion_ba.initial_points, fusion_ba.initial_point_ids, data.points_gt);
  const pwmp::LineMetrics lm = pwmp::evaluateLines(
      fusion_ba.line_dirs, fusion_ba.line_closest, fusion_ba.line_ids,
      data.lines_gt);
  const pwmp::LineMetrics lm_init = pwmp::evaluateLines(
      fusion_ba.initial_line_dirs, fusion_ba.initial_line_closest,
      fusion_ba.initial_line_ids, data.lines_gt);

  std::cout << "  边数 " << fusion_ba.num_edges << ", 迭代 "
            << fusion_ba.iterations << ", 时间 " << fusion_ba.time_ms
            << " ms\n";
  std::cout << "  chi2: " << fusion_ba.initial_chi2 << " -> "
            << fusion_ba.final_chi2 << "\n";
  printDiagnostics(fusion_ba);
  printPoseMetrics("pose", pm);
  printPoseMetrics("pose-free", pm_free);
  std::cout << "  点误差 mean/rmse/max: " << ptm.mean << " / " << ptm.rmse
            << " / " << ptm.max << " m (" << ptm.count
            << "); aligned rmse " << ptm.rmse_aligned
            << " m; init rmse/aligned " << ptm_init.rmse << " / "
            << ptm_init.rmse_aligned << " m\n";
  std::cout << "  线方向误差 mean/max: " << lm.dir_mean_rad << " / "
            << lm.dir_max_rad << " rad (init mean " << lm_init.dir_mean_rad
            << ")\n";
  std::cout << "  线垂距误差 mean/max: " << lm.dist_mean_m << " / "
            << lm.dist_max_m << " m (" << lm.count << "; init mean "
            << lm_init.dist_mean_m << ")\n";

  summary << "ok 1\n";
  summary << "edges " << fusion_ba.num_edges << "\n";
  summary << "iterations " << fusion_ba.iterations << "\n";
  summary << "time_ms " << fusion_ba.time_ms << "\n";
  summary << "initial_chi2 " << fusion_ba.initial_chi2 << "\n";
  summary << "final_chi2 " << fusion_ba.final_chi2 << "\n";
  writeDiagnostics(summary, fusion_ba);
  summary << "ape_aligned_rmse " << pm.ape_aligned_rmse << "\n";
  summary << "ape_unaligned_rmse " << pm.ape_unaligned_rmse << "\n";
  summary << "rot_mean_deg " << pm.rot_mean_deg << "\n";
  summary << "rot_max_deg " << pm.rot_max_deg << "\n";
  summary << "free_ape_aligned_rmse " << pm_free.ape_aligned_rmse << "\n";
  summary << "free_rot_mean_deg " << pm_free.rot_mean_deg << "\n";
  writeStopAndShape(summary, fusion_ba, data.poses_gt, pm, pm_free);
  summary << "point_count " << ptm.count << "\n";
  summary << "point_rmse " << ptm.rmse << "\n";
  summary << "point_rmse_aligned " << ptm.rmse_aligned << "\n";
  summary << "point_max " << ptm.max << "\n";
  summary << "initial_point_rmse " << ptm_init.rmse << "\n";
  summary << "initial_point_rmse_aligned " << ptm_init.rmse_aligned << "\n";
  summary << "line_count " << lm.count << "\n";
  summary << "line_dir_mean_rad " << lm.dir_mean_rad << "\n";
  summary << "line_dir_max_rad " << lm.dir_max_rad << "\n";
  summary << "line_dist_mean_m " << lm.dist_mean_m << "\n";
  summary << "line_dist_max_m " << lm.dist_max_m << "\n";
  summary << "initial_line_dir_mean_rad " << lm_init.dir_mean_rad << "\n";
  summary << "initial_line_dist_mean_m " << lm_init.dist_mean_m << "\n";

  writePoses(out_dir + "/point_line_ba_poses.txt", fusion_ba.poses);
  writePoints(out_dir + "/point_line_ba_points.txt", fusion_ba.points,
              fusion_ba.point_ids);
  writeLines(out_dir + "/point_line_ba_lines.txt", fusion_ba.line_dirs,
             fusion_ba.line_closest, fusion_ba.line_ids);
}

}  // namespace

int main(int argc, char** argv) {
  std::string data_dir = "data/dataset";
  std::string out_dir = "results/ba";
  std::string gauge_mode = "init";
  pwmp::BAOptions options;
  bool run_joint = false;
  int window = 0;  // 0 = all observations (global baseline)
  double line_huber = -1.0;  // <0 = same as point

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      std::cout << "用法: " << argv[0]
                << " [--data DIR] [--out DIR] [--max-iter N] [--no-huber]"
                   " [--gauge-mode init|gt] [--stop-tol X] [--huber-delta X]"
                   " [--line-huber X] [--window W] [--joint]\n";
      return 0;
    } else if (arg == "--data" && i + 1 < argc) {
      data_dir = argv[++i];
    } else if (arg == "--out" && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (arg == "--max-iter" && i + 1 < argc) {
      options.max_iterations = std::stoi(argv[++i]);
    } else if (arg == "--gauge-mode" && i + 1 < argc) {
      gauge_mode = argv[++i];
    } else if (arg == "--stop-tol" && i + 1 < argc) {
      options.stop_rel_cost = std::stod(argv[++i]);
    } else if (arg == "--huber-delta" && i + 1 < argc) {
      const double delta = std::stod(argv[++i]);
      options.point_huber_delta = delta;
      options.line_huber_delta = delta;
    } else if (arg == "--window" && i + 1 < argc) {
      window = std::stoi(argv[++i]);
      if (window < 0) window = 0;
    } else if (arg == "--line-huber" && i + 1 < argc) {
      line_huber = std::stod(argv[++i]);
    } else if (arg == "--no-huber") {
      options.use_huber = false;
    } else if (arg == "--joint") {
      run_joint = true;
    } else {
      std::cerr << "未知参数: " << arg << "\n";
      return 1;
    }
  }

  if (gauge_mode != "init" && gauge_mode != "gt") {
    std::cerr << "未知 --gauge-mode: " << gauge_mode << " (可选 init / gt)\n";
    return 1;
  }

  options.window = window;
  if (line_huber >= 0.0) options.line_huber_delta = line_huber;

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
    options.gauge_baseline = endToEndBaseline(data.poses_gt);
  }

  const pwmp::PoseMetrics init_pose =
      pwmp::evaluatePoses(data.poses_init, data.poses_gt);

  const pwmp::BAResult point_ba = pwmp::runPointBA(data, options);
  const pwmp::BAResult line_ba = pwmp::runLineBA(data, options);

  std::ofstream summary(out_dir + "/summary.txt");
  summary << std::setprecision(10);
  summary << "window " << window << "\n";

  std::cout << "========== BA Step 1 ==========\n";
  std::cout << "数据: " << data_dir << "  帧数 " << data.poses_gt.size()
            << "  点 " << data.points_gt.size() << "  线 "
            << data.lines_gt.size() << "\n";
  std::cout << "初始位姿:\n";
  printPoseMetrics("init", init_pose);
  const pwmp::PoseMetrics init_free =
      pwmp::evaluatePoses(freePoses(data.poses_init), freePoses(data.poses_gt));
  printPoseMetrics("init-free", init_free);
  summary << "init_ape_aligned_rmse " << init_pose.ape_aligned_rmse << "\n";
  summary << "init_ape_unaligned_rmse " << init_pose.ape_unaligned_rmse
          << "\n";
  summary << "init_rot_mean_deg " << init_pose.rot_mean_deg << "\n";
  summary << "init_free_ape_aligned_rmse " << init_free.ape_aligned_rmse
          << "\n";
  summary << "init_free_rot_mean_deg " << init_free.rot_mean_deg << "\n";

  std::cout << "\n[Point BA]\n";
  summary << "\n[point_ba]\n";
  summary << "method Point BA\n";
  summary << "category point_ba\n";
  if (!point_ba.ok) {
    std::cout << "  失败: 没有可用边或求解失败\n";
    summary << "ok 0\n";
  } else {
    const pwmp::PoseMetrics pm =
        pwmp::evaluatePoses(point_ba.poses, data.poses_gt);
    const pwmp::PointMetrics ptm =
        pwmp::evaluatePoints(point_ba.points, point_ba.point_ids,
                             data.points_gt);
    const pwmp::PointMetrics ptm_init = pwmp::evaluatePoints(
        point_ba.initial_points, point_ba.initial_point_ids, data.points_gt);
    std::cout << "  边数 " << point_ba.num_edges << ", 迭代 "
              << point_ba.iterations << ", 时间 " << point_ba.time_ms
              << " ms\n";
    std::cout << "  chi2: " << point_ba.initial_chi2 << " -> "
              << point_ba.final_chi2 << "\n";
    printDiagnostics(point_ba);
    const pwmp::PoseMetrics pm_free = pwmp::evaluatePoses(
        freePoses(point_ba.poses), freePoses(data.poses_gt));
    printPoseMetrics("pose", pm);
    printPoseMetrics("pose-free", pm_free);
    std::cout << "  点误差 mean/rmse/max: " << ptm.mean << " / " << ptm.rmse
              << " / " << ptm.max << " m (" << ptm.count
              << "); aligned rmse " << ptm.rmse_aligned
              << " m; init rmse/aligned " << ptm_init.rmse << " / "
              << ptm_init.rmse_aligned << " m\n";

    summary << "ok 1\n";
    summary << "edges " << point_ba.num_edges << "\n";
    summary << "iterations " << point_ba.iterations << "\n";
    summary << "time_ms " << point_ba.time_ms << "\n";
    summary << "initial_chi2 " << point_ba.initial_chi2 << "\n";
    summary << "final_chi2 " << point_ba.final_chi2 << "\n";
    writeDiagnostics(summary, point_ba);
    summary << "ape_aligned_rmse " << pm.ape_aligned_rmse << "\n";
    summary << "ape_unaligned_rmse " << pm.ape_unaligned_rmse << "\n";
    summary << "rot_mean_deg " << pm.rot_mean_deg << "\n";
    summary << "rot_max_deg " << pm.rot_max_deg << "\n";
    summary << "free_ape_aligned_rmse " << pm_free.ape_aligned_rmse << "\n";
    summary << "free_rot_mean_deg " << pm_free.rot_mean_deg << "\n";
    writeStopAndShape(summary, point_ba, data.poses_gt, pm, pm_free);
    summary << "point_count " << ptm.count << "\n";
    summary << "point_mean " << ptm.mean << "\n";
    summary << "point_rmse " << ptm.rmse << "\n";
    summary << "point_rmse_aligned " << ptm.rmse_aligned << "\n";
    summary << "point_max " << ptm.max << "\n";
    summary << "initial_point_rmse " << ptm_init.rmse << "\n";
    summary << "initial_point_rmse_aligned " << ptm_init.rmse_aligned
            << "\n";

    writePoses(out_dir + "/point_ba_poses.txt", point_ba.poses);
    writePoints(out_dir + "/point_ba_points.txt", point_ba.points,
                point_ba.point_ids);
  }

  std::cout << "\n[Line BA]\n";
  summary << "\n[line_ba]\n";
  summary << "method Line BA\n";
  summary << "category line_ba\n";
  if (!line_ba.ok) {
    std::cout << "  失败: 没有可用边或求解失败\n";
    summary << "ok 0\n";
  } else {
    const pwmp::PoseMetrics pm =
        pwmp::evaluatePoses(line_ba.poses, data.poses_gt);
    const pwmp::LineMetrics lm = pwmp::evaluateLines(
        line_ba.line_dirs, line_ba.line_closest, line_ba.line_ids,
        data.lines_gt);
    const pwmp::LineMetrics lm_init = pwmp::evaluateLines(
        line_ba.initial_line_dirs, line_ba.initial_line_closest,
        line_ba.initial_line_ids, data.lines_gt);
    std::cout << "  边数 " << line_ba.num_edges << ", 迭代 "
              << line_ba.iterations << ", 时间 " << line_ba.time_ms
              << " ms\n";
    std::cout << "  chi2: " << line_ba.initial_chi2 << " -> "
              << line_ba.final_chi2 << "\n";
    printDiagnostics(line_ba);
    const pwmp::PoseMetrics pm_free = pwmp::evaluatePoses(
        freePoses(line_ba.poses), freePoses(data.poses_gt));
    printPoseMetrics("pose", pm);
    printPoseMetrics("pose-free", pm_free);
    std::cout << "  线方向误差 mean/max: " << lm.dir_mean_rad << " / "
              << lm.dir_max_rad << " rad (init mean "
              << lm_init.dir_mean_rad << ")\n";
    std::cout << "  线垂距误差 mean/max: " << lm.dist_mean_m << " / "
              << lm.dist_max_m << " m (" << lm.count << "; init mean "
              << lm_init.dist_mean_m << ")\n";

    summary << "ok 1\n";
    summary << "edges " << line_ba.num_edges << "\n";
    summary << "iterations " << line_ba.iterations << "\n";
    summary << "time_ms " << line_ba.time_ms << "\n";
    summary << "initial_chi2 " << line_ba.initial_chi2 << "\n";
    summary << "final_chi2 " << line_ba.final_chi2 << "\n";
    writeDiagnostics(summary, line_ba);
    summary << "ape_aligned_rmse " << pm.ape_aligned_rmse << "\n";
    summary << "ape_unaligned_rmse " << pm.ape_unaligned_rmse << "\n";
    summary << "rot_mean_deg " << pm.rot_mean_deg << "\n";
    summary << "rot_max_deg " << pm.rot_max_deg << "\n";
    summary << "free_ape_aligned_rmse " << pm_free.ape_aligned_rmse << "\n";
    summary << "free_rot_mean_deg " << pm_free.rot_mean_deg << "\n";
    writeStopAndShape(summary, line_ba, data.poses_gt, pm, pm_free);
    summary << "line_count " << lm.count << "\n";
    summary << "line_dir_mean_rad " << lm.dir_mean_rad << "\n";
    summary << "line_dir_max_rad " << lm.dir_max_rad << "\n";
    summary << "line_dist_mean_m " << lm.dist_mean_m << "\n";
    summary << "line_dist_max_m " << lm.dist_max_m << "\n";
    summary << "initial_line_dir_mean_rad " << lm_init.dir_mean_rad << "\n";
    summary << "initial_line_dist_mean_m " << lm_init.dist_mean_m << "\n";

    writePoses(out_dir + "/line_ba_poses.txt", line_ba.poses);
    writeLines(out_dir + "/line_ba_lines.txt", line_ba.line_dirs,
               line_ba.line_closest, line_ba.line_ids);
  }

  if (run_joint) {
    runJointBA(data, options, out_dir, summary);
  }

  std::cout << "\n结果已保存到 " << out_dir << "\n";
  return 0;
}
