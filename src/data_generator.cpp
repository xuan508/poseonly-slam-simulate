#include "pwmp/data_generator.h"

#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <utility>

namespace pwmp {
namespace {

constexpr uint64_t kSeedPoints = 0x9e3779b97f4a7c15ULL;
constexpr uint64_t kSeedLines = 0xc2b2ae3d27d4eb4fULL;
constexpr uint64_t kSeedPose = 0x165667b19e3779f9ULL;
constexpr uint64_t kSeedPointPixel = 0x27d4eb2f165667c5ULL;
constexpr uint64_t kSeedLinePixel = 0x5bd1e9955bd1e995ULL;

Eigen::Vector3d randomUnitVector(std::mt19937_64& rng) {
  std::normal_distribution<double> normal(0.0, 1.0);
  Eigen::Vector3d v;
  do {
    v = Eigen::Vector3d(normal(rng), normal(rng), normal(rng));
  } while (v.norm() < 1e-9);
  return v.normalized();
}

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

void observationCountStats(const std::vector<int>& counts, int& min_obs,
                           int& max_obs) {
  if (counts.empty()) {
    min_obs = 0;
    max_obs = 0;
    return;
  }
  min_obs = *std::min_element(counts.begin(), counts.end());
  max_obs = *std::max_element(counts.begin(), counts.end());
}

}  // namespace

DataGenerator::DataGenerator(const GeneratorParams& params) : params_(params) {}

std::vector<Pose> DataGenerator::generateTrajectory() const {
  std::vector<Pose> poses;
  if (params_.num_frames <= 0) return poses;

  poses.reserve(params_.num_frames);
  const double pi = std::acos(-1.0);
  for (int i = 0; i < params_.num_frames; ++i) {
    const double t =
        (params_.num_frames > 1) ? static_cast<double>(i) / (params_.num_frames - 1)
                                 : 0.5;
    const Eigen::Vector3d center(
        params_.traj_center_x + params_.traj_length * (t - 0.5),
        params_.traj_y_sway * std::sin(pi * t), 0.0);

    Pose pose;
    if (params_.traj_mode == TrajectoryMode::kForward) {
      // Camera axes aligned with the world: x right, y up, z forward.
      pose.R_cw = Eigen::Matrix3d::Identity();
    } else {
      Eigen::Vector3d z_axis = (params_.look_at - center).normalized();
      Eigen::Vector3d up(0.0, 1.0, 0.0);
      Eigen::Vector3d x_axis = up.cross(z_axis);
      if (x_axis.norm() < 1e-6) {
        x_axis = Eigen::Vector3d(1.0, 0.0, 0.0).cross(z_axis);
      }
      x_axis.normalize();
      Eigen::Vector3d y_axis = z_axis.cross(x_axis).normalized();

      Eigen::Matrix3d R_wc;
      R_wc.col(0) = x_axis;
      R_wc.col(1) = y_axis;
      R_wc.col(2) = z_axis;
      pose.R_cw = R_wc.transpose();
    }
    pose.t_cw = -pose.R_cw * center;
    poses.push_back(pose);
  }
  return poses;
}

void DataGenerator::addPoseNoise(std::mt19937_64& rng,
                                 std::vector<Pose>& poses) const {
  const double rot_std = params_.rot_noise_deg * std::acos(-1.0) / 180.0;
  const bool use_rot = rot_std > 0.0;
  const bool use_trans = params_.trans_noise > 0.0;
  if (!use_rot && !use_trans) return;

  // std::normal_distribution requires a positive stddev; use a dummy when the
  // corresponding noise is disabled and skip drawing from it.
  std::normal_distribution<double> angle_dist(0.0, use_rot ? rot_std : 1.0);
  std::normal_distribution<double> trans_dist(
      0.0, use_trans ? params_.trans_noise : 1.0);

  for (Pose& pose : poses) {
    Eigen::Vector3d center = pose.cameraCenter();
    if (use_rot) {
      const Eigen::Vector3d axis = randomUnitVector(rng);
      const Eigen::Matrix3d dR =
          Eigen::AngleAxisd(angle_dist(rng), axis).toRotationMatrix();
      pose.R_cw = dR * pose.R_cw;
    }
    if (use_trans) {
      center +=
          Eigen::Vector3d(trans_dist(rng), trans_dist(rng), trans_dist(rng));
    }
    pose.t_cw = -pose.R_cw * center;
  }
}

bool DataGenerator::projectPoint(const Pose& pose, const Eigen::Vector3d& Pw,
                                 Eigen::Vector2d& uv) const {
  const Eigen::Vector3d Pc = pose.R_cw * Pw + pose.t_cw;
  if (Pc.z() <= 1e-6) return false;
  const double u = params_.K.fx * Pc.x() / Pc.z() + params_.K.cx;
  const double v = params_.K.fy * Pc.y() / Pc.z() + params_.K.cy;
  if (u < 0.0 || u >= params_.K.width || v < 0.0 || v >= params_.K.height) {
    return false;
  }
  uv = Eigen::Vector2d(u, v);
  return true;
}

bool DataGenerator::projectSegment(const Pose& pose, const Line3D& line,
                                   Eigen::Vector2d& uv0,
                                   Eigen::Vector2d& uv1) const {
  return projectPoint(pose, line.p0, uv0) && projectPoint(pose, line.p1, uv1);
}

void DataGenerator::generate() {
  poses_gt_ = generateTrajectory();
  poses_init_ = poses_gt_;
  {
    std::mt19937_64 rng(params_.seed ^ kSeedPose);
    addPoseNoise(rng, poses_init_);
  }

  points_gt_.clear();
  lines_gt_.clear();
  point_obs_.clear();
  line_obs_.clear();
  stats_ = GenerationStats{};

  // ---------- scene: points and lines (independent of frame count) ----------
  {
    std::mt19937_64 rng(params_.seed ^ kSeedPoints);
    std::uniform_real_distribution<double> dist_x(params_.box_min.x(),
                                                  params_.box_max.x());
    std::uniform_real_distribution<double> dist_y(params_.box_min.y(),
                                                  params_.box_max.y());
    std::uniform_real_distribution<double> dist_z(params_.box_min.z(),
                                                  params_.box_max.z());
    points_gt_.reserve(params_.num_points);
    for (int i = 0; i < params_.num_points; ++i) {
      points_gt_.emplace_back(dist_x(rng), dist_y(rng), dist_z(rng));
    }
    stats_.points_complete =
        static_cast<int>(points_gt_.size()) == params_.num_points;
  }

  {
    std::mt19937_64 rng(params_.seed ^ kSeedLines);
    std::uniform_real_distribution<double> dist_x(params_.box_min.x(),
                                                  params_.box_max.x());
    std::uniform_real_distribution<double> dist_y(params_.box_min.y(),
                                                  params_.box_max.y());
    std::uniform_real_distribution<double> dist_z(params_.box_min.z(),
                                                  params_.box_max.z());
    lines_gt_.reserve(params_.num_lines);
    const int max_attempts = std::max(10000, params_.num_lines * 400);
    int attempts = 0;
    while (static_cast<int>(lines_gt_.size()) < params_.num_lines &&
           attempts < max_attempts) {
      ++attempts;
      Line3D line;
      line.p0 = Eigen::Vector3d(dist_x(rng), dist_y(rng), dist_z(rng));
      line.p1 = Eigen::Vector3d(dist_x(rng), dist_y(rng), dist_z(rng));
      if (line.length() < 0.2) continue;
      lines_gt_.push_back(line);
    }
    stats_.lines_complete =
        static_cast<int>(lines_gt_.size()) == params_.num_lines;
  }

  // ---------- observations: points ----------
  {
    std::mt19937_64 rng_pixel(params_.seed ^ kSeedPointPixel);
    const bool use_pixel_noise = params_.pixel_noise > 0.0;
    std::normal_distribution<double> pixel(
        0.0, use_pixel_noise ? params_.pixel_noise : 1.0);

    for (int f = 0; f < static_cast<int>(poses_gt_.size()); ++f) {
      for (int pid = 0; pid < static_cast<int>(points_gt_.size()); ++pid) {
        Eigen::Vector2d uv;
        if (!projectPoint(poses_gt_[f], points_gt_[pid], uv)) continue;
        if (use_pixel_noise) {
          uv += Eigen::Vector2d(pixel(rng_pixel), pixel(rng_pixel));
        }
        point_obs_.push_back({f, pid, uv});
      }
    }
  }

  // ---------- observations: lines ----------
  {
    std::mt19937_64 rng_pixel(params_.seed ^ kSeedLinePixel);
    const bool use_pixel_noise = params_.pixel_noise > 0.0;
    std::normal_distribution<double> pixel(
        0.0, use_pixel_noise ? params_.pixel_noise : 1.0);

    for (int f = 0; f < static_cast<int>(poses_gt_.size()); ++f) {
      for (int lid = 0; lid < static_cast<int>(lines_gt_.size()); ++lid) {
        Eigen::Vector2d uv0, uv1;
        if (!projectSegment(poses_gt_[f], lines_gt_[lid], uv0, uv1)) continue;
        if ((uv1 - uv0).norm() < params_.min_line_pixel_length) continue;
        if (use_pixel_noise) {
          uv0 += Eigen::Vector2d(pixel(rng_pixel), pixel(rng_pixel));
          uv1 += Eigen::Vector2d(pixel(rng_pixel), pixel(rng_pixel));
        }

        const Eigen::Vector3d h0(uv0.x(), uv0.y(), 1.0);
        const Eigen::Vector3d h1(uv1.x(), uv1.y(), 1.0);
        Eigen::Vector3d lvec = h0.cross(h1);
        const double norm = std::hypot(lvec.x(), lvec.y());
        if (norm < 1e-12) continue;
        lvec /= norm;
        line_obs_.push_back({f, lid, lvec, uv0, uv1});
      }
    }
  }

  // ---------- stats ----------
  stats_.point_observations = static_cast<int>(point_obs_.size());
  stats_.line_observations = static_cast<int>(line_obs_.size());

  std::vector<int> point_counts(points_gt_.size(), 0);
  for (const PointObservation& o : point_obs_) {
    if (o.point_id >= 0 && o.point_id < static_cast<int>(point_counts.size())) {
      ++point_counts[o.point_id];
    }
  }
  observationCountStats(point_counts, stats_.min_point_obs,
                        stats_.max_point_obs);
  stats_.points_with_obs = static_cast<int>(
      std::count_if(point_counts.begin(), point_counts.end(),
                    [](int c) { return c > 0; }));
  stats_.usable_points = static_cast<int>(
      std::count_if(point_counts.begin(), point_counts.end(),
                    [&](int c) { return c >= params_.min_observations; }));

  std::vector<int> line_counts(lines_gt_.size(), 0);
  for (const LineObservation& o : line_obs_) {
    if (o.line_id >= 0 && o.line_id < static_cast<int>(line_counts.size())) {
      ++line_counts[o.line_id];
    }
  }
  observationCountStats(line_counts, stats_.min_line_obs, stats_.max_line_obs);
  stats_.lines_with_obs = static_cast<int>(
      std::count_if(line_counts.begin(), line_counts.end(),
                    [](int c) { return c > 0; }));
  stats_.usable_lines = static_cast<int>(
      std::count_if(line_counts.begin(), line_counts.end(),
                    [&](int c) { return c >= params_.min_observations; }));
}

bool DataGenerator::save(const std::string& dir) const {
  if (!makeDirectories(dir)) {
    std::cerr << "无法创建目录 " << dir << std::endl;
    return false;
  }
  const int precision = 12;
  bool ok = true;

  auto open = [&](const char* name, std::ofstream& ofs) {
    const std::string path = dir + "/" + name;
    ofs.open(path);
    if (!ofs) {
      std::cerr << "无法写入 " << path << std::endl;
      ok = false;
      return false;
    }
    ofs << std::setprecision(precision);
    return true;
  };

  {
    std::ofstream ofs;
    if (open("camera_intrinsics.txt", ofs)) {
      ofs << params_.K.fx << " " << params_.K.fy << " " << params_.K.cx << " "
          << params_.K.cy << " " << params_.K.width << " " << params_.K.height
          << "\n";
    }
  }

  {
    std::ofstream ofs;
    if (open("poses_gt.txt", ofs)) {
      for (int i = 0; i < static_cast<int>(poses_gt_.size()); ++i) {
        const Pose& p = poses_gt_[i];
        ofs << i;
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 3; ++c) ofs << " " << p.R_cw(r, c);
        }
        ofs << " " << p.t_cw.x() << " " << p.t_cw.y() << " " << p.t_cw.z()
            << "\n";
      }
    }
  }

  {
    std::ofstream ofs;
    if (open("poses_init.txt", ofs)) {
      for (int i = 0; i < static_cast<int>(poses_init_.size()); ++i) {
        const Pose& p = poses_init_[i];
        ofs << i;
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 3; ++c) ofs << " " << p.R_cw(r, c);
        }
        ofs << " " << p.t_cw.x() << " " << p.t_cw.y() << " " << p.t_cw.z()
            << "\n";
      }
    }
  }

  {
    std::ofstream ofs;
    if (open("points_gt.txt", ofs)) {
      for (int i = 0; i < static_cast<int>(points_gt_.size()); ++i) {
        const Eigen::Vector3d& P = points_gt_[i];
        ofs << i << " " << P.x() << " " << P.y() << " " << P.z() << "\n";
      }
    }
  }

  {
    std::ofstream ofs;
    if (open("lines_gt.txt", ofs)) {
      for (int i = 0; i < static_cast<int>(lines_gt_.size()); ++i) {
        const Line3D& L = lines_gt_[i];
        ofs << i << " " << L.p0.x() << " " << L.p0.y() << " " << L.p0.z()
            << " " << L.p1.x() << " " << L.p1.y() << " " << L.p1.z() << "\n";
      }
    }
  }

  {
    std::ofstream ofs;
    if (open("point_observations.txt", ofs)) {
      for (const PointObservation& o : point_obs_) {
        ofs << o.frame_id << " " << o.point_id << " " << o.uv.x() << " "
            << o.uv.y() << "\n";
      }
    }
  }

  {
    std::ofstream ofs;
    if (open("line_observations.txt", ofs)) {
      for (const LineObservation& o : line_obs_) {
        ofs << o.frame_id << " " << o.line_id << " " << o.l.x() << " "
            << o.l.y() << " " << o.l.z() << " " << o.uv0.x() << " "
            << o.uv0.y() << " " << o.uv1.x() << " " << o.uv1.y() << "\n";
      }
    }
  }

  {
    std::ofstream ofs;
    if (open("metadata.txt", ofs)) {
      ofs << "seed " << params_.seed << "\n";
      ofs << "num_frames " << params_.num_frames << "\n";
      ofs << "num_points " << params_.num_points << "\n";
      ofs << "num_lines " << params_.num_lines << "\n";
      ofs << "pixel_noise " << params_.pixel_noise << "\n";
      ofs << "rot_noise_deg " << params_.rot_noise_deg << "\n";
      ofs << "trans_noise " << params_.trans_noise << "\n";
      ofs << "min_observations " << params_.min_observations << "\n";
      ofs << "min_line_pixel_length " << params_.min_line_pixel_length << "\n";
      ofs << "box_min " << params_.box_min.x() << " " << params_.box_min.y()
          << " " << params_.box_min.z() << "\n";
      ofs << "box_max " << params_.box_max.x() << " " << params_.box_max.y()
          << " " << params_.box_max.z() << "\n";
      ofs << "traj_center_x " << params_.traj_center_x << "\n";
      ofs << "traj_length " << params_.traj_length << "\n";
      ofs << "traj_y_sway " << params_.traj_y_sway << "\n";
      ofs << "traj_mode "
          << (params_.traj_mode == TrajectoryMode::kForward ? "forward"
                                                            : "lookat")
          << "\n";
      ofs << "look_at " << params_.look_at.x() << " " << params_.look_at.y()
          << " " << params_.look_at.z() << "\n";
      ofs << "fx " << params_.K.fx << "\n";
      ofs << "fy " << params_.K.fy << "\n";
      ofs << "cx " << params_.K.cx << "\n";
      ofs << "cy " << params_.K.cy << "\n";
      ofs << "width " << params_.K.width << "\n";
      ofs << "height " << params_.K.height << "\n";
    }
  }

  {
    std::ofstream ofs;
    if (open("summary.txt", ofs)) {
      ofs << "frames " << poses_gt_.size() << "\n";
      ofs << "points " << points_gt_.size() << "\n";
      ofs << "point_observations " << stats_.point_observations << "\n";
      ofs << "min_point_obs " << stats_.min_point_obs << "\n";
      ofs << "max_point_obs " << stats_.max_point_obs << "\n";
      ofs << "points_with_obs " << stats_.points_with_obs << "\n";
      ofs << "usable_points " << stats_.usable_points << "\n";
      ofs << "lines " << lines_gt_.size() << "\n";
      ofs << "line_observations " << stats_.line_observations << "\n";
      ofs << "min_line_obs " << stats_.min_line_obs << "\n";
      ofs << "max_line_obs " << stats_.max_line_obs << "\n";
      ofs << "lines_with_obs " << stats_.lines_with_obs << "\n";
      ofs << "usable_lines " << stats_.usable_lines << "\n";
      ofs << "points_complete " << (stats_.points_complete ? 1 : 0) << "\n";
      ofs << "lines_complete " << (stats_.lines_complete ? 1 : 0) << "\n";
    }
  }

  return ok;
}

}  // namespace pwmp
