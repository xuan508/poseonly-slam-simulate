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
constexpr uint64_t kSeedPointDrop = 0x9e3779b97f4a7c15ULL ^ 0x5bd1e9955bd1e995ULL;
constexpr uint64_t kSeedObstacles = 0x85ebca77c2b2ae63ULL;
constexpr uint64_t kSeedTexture = 0x27d4eb2f165667c5ULL ^ 0xc2b2ae3d27d4eb4fULL;
constexpr uint64_t kSeedPointTrack = 0x9e3779b97f4a7c15ULL ^ 0x85ebca77c2b2ae63ULL;
constexpr uint64_t kSeedLineTrack = 0xc2b2ae3d27d4eb4fULL ^ 0x85ebca77c2b2ae63ULL;
constexpr uint64_t kSeedPointOutlier = 0x5bd1e9955bd1e995ULL ^ 0x27d4eb2f165667c5ULL;
constexpr uint64_t kSeedLineOutlier = 0x165667b19e3779f9ULL ^ 0x85ebca77c2b2ae63ULL;

Eigen::Vector3d randomUnitVector(std::mt19937_64& rng) {
  std::normal_distribution<double> normal(0.0, 1.0);
  Eigen::Vector3d v;
  do {
    v = Eigen::Vector3d(normal(rng), normal(rng), normal(rng));
  } while (v.norm() < 1e-9);
  return v.normalized();
}

// 轴对齐走廊表面：normal_axis 上的坐标为 value，面内两个轴为
// u_axis/v_axis。inward_sign 指向走廊内部。
struct RoomPlane {
  int axis = 2;
  double value = 0.0;
  int u_axis = 0;
  int v_axis = 1;
  double u_min = 0.0;
  double u_max = 0.0;
  double v_min = 0.0;
  double v_max = 0.0;
  double inward_sign = 1.0;
  int id = -1;

  double area() const { return (u_max - u_min) * (v_max - v_min); }
};

struct RoomBox {
  Eigen::Vector3d min = Eigen::Vector3d::Zero();
  Eigen::Vector3d max = Eigen::Vector3d::Zero();
  int id = -1;
};

struct TexturePatch {
  int plane_id = -1;
  double u_min = 0.0;
  double u_max = 0.0;
  double v_min = 0.0;
  double v_max = 0.0;
};

Eigen::Vector3d roomPlanePoint(const RoomPlane& plane, double u, double v,
                               double offset) {
  Eigen::Vector3d P = Eigen::Vector3d::Zero();
  P[plane.axis] = plane.value + plane.inward_sign * offset;
  P[plane.u_axis] = u;
  P[plane.v_axis] = v;
  return P;
}

bool projectPointFree(const Pose& pose, const Eigen::Vector3d& Pw,
                      const CameraIntrinsics& K, Eigen::Vector2d* uv) {
  const Eigen::Vector3d Pc = pose.R_cw * Pw + pose.t_cw;
  if (Pc.z() <= 1e-6) return false;
  *uv = Eigen::Vector2d(K.fx * Pc.x() / Pc.z() + K.cx,
                        K.fy * Pc.y() / Pc.z() + K.cy);
  return std::isfinite(uv->x()) && std::isfinite(uv->y());
}

bool rayBlockedByPlane(const Eigen::Vector3d& c, const Eigen::Vector3d& P,
                       const RoomPlane& plane) {
  const Eigen::Vector3d dir = P - c;
  const double denom = dir[plane.axis];
  if (std::abs(denom) < 1e-12) return false;
  const double t = (plane.value - c[plane.axis]) / denom;
  if (t <= 1e-6 || t >= 1.0 - 1e-6) return false;
  const double u = c[plane.u_axis] + t * dir[plane.u_axis];
  const double v = c[plane.v_axis] + t * dir[plane.v_axis];
  return u >= plane.u_min && u <= plane.u_max && v >= plane.v_min &&
         v <= plane.v_max;
}

bool rayBlockedByBox(const Eigen::Vector3d& c, const Eigen::Vector3d& P,
                     const RoomBox& box) {
  const Eigen::Vector3d dir = P - c;
  double t0 = 0.0;
  double t1 = 1.0;
  for (int k = 0; k < 3; ++k) {
    if (std::abs(dir[k]) < 1e-12) {
      if (c[k] < box.min[k] || c[k] > box.max[k]) return false;
      continue;
    }
    double ta = (box.min[k] - c[k]) / dir[k];
    double tb = (box.max[k] - c[k]) / dir[k];
    if (ta > tb) std::swap(ta, tb);
    t0 = std::max(t0, ta);
    t1 = std::min(t1, tb);
    if (t0 > t1) return false;
  }
  return t0 < 1.0 - 1e-6 && t1 > 1e-6;
}

bool occludedByScene(const Eigen::Vector3d& c, const Eigen::Vector3d& P,
                     const std::vector<RoomPlane>& planes, int skip_plane,
                     const std::vector<RoomBox>& boxes, int skip_box) {
  for (const RoomPlane& plane : planes) {
    if (plane.id == skip_plane) continue;
    if (rayBlockedByPlane(c, P, plane)) return true;
  }
  for (const RoomBox& box : boxes) {
    if (box.id == skip_box) continue;
    if (rayBlockedByBox(c, P, box)) return true;
  }
  return false;
}

// Liang-Barsky：把二维线段裁剪到 [0, width-1] x [0, height-1]。
bool clipSegmentToImage(Eigen::Vector2d* a, Eigen::Vector2d* b, double width,
                        double height) {
  double x0 = a->x();
  double y0 = a->y();
  double x1 = b->x();
  double y1 = b->y();
  const double dx = x1 - x0;
  const double dy = y1 - y0;
  double t0 = 0.0;
  double t1 = 1.0;
  const double p[4] = {-dx, dx, -dy, dy};
  const double q[4] = {x0, width - 1.0 - x0, y0, height - 1.0 - y0};
  for (int i = 0; i < 4; ++i) {
    if (std::abs(p[i]) < 1e-12) {
      if (q[i] < 0.0) return false;
    } else {
      const double r = q[i] / p[i];
      if (p[i] < 0.0) {
        if (r > t1) return false;
        if (r > t0) t0 = r;
      } else {
        if (r < t0) return false;
        if (r < t1) t1 = r;
      }
    }
  }
  if (t0 > t1) return false;
  *a = Eigen::Vector2d(x0 + t0 * dx, y0 + t0 * dy);
  *b = Eigen::Vector2d(x0 + t1 * dx, y0 + t1 * dy);
  return true;
}

bool pointObserved(const Pose& pose, const Eigen::Vector3d& P,
                   const std::vector<RoomPlane>& planes, int host_plane,
                   const std::vector<RoomBox>& boxes, bool use_occlusion,
                   const CameraIntrinsics& K, Eigen::Vector2d* uv) {
  if (!projectPointFree(pose, P, K, uv)) return false;
  if (uv->x() < 0.0 || uv->x() >= K.width || uv->y() < 0.0 ||
      uv->y() >= K.height) {
    return false;
  }
  if (!use_occlusion) return true;
  return !occludedByScene(pose.cameraCenter(), P, planes, host_plane, boxes, -1);
}

// 返回线段在当前帧的可见部分（可能被遮挡或裁剪），并给出是否只看到
// 一部分。两端点已投影到图像；调用者再做像素长度过滤。
bool lineFrameEndpoints(const Pose& pose, const Line3D& line,
                        const std::vector<RoomPlane>& planes, int host_plane,
                        const std::vector<RoomBox>& boxes, bool use_occlusion,
                        const CameraIntrinsics& K, Eigen::Vector2d* uv0,
                        Eigen::Vector2d* uv1, bool* partial,
                        bool* occluded_out = nullptr) {
  constexpr int kSamples = 33;
  const Eigen::Vector3d c = pose.cameraCenter();
  std::vector<char> visible(kSamples, 0);
  bool any_occluded = false;
  for (int i = 0; i < kSamples; ++i) {
    const double s = static_cast<double>(i) / (kSamples - 1);
    const Eigen::Vector3d P = line.p0 + s * (line.p1 - line.p0);
    const Eigen::Vector3d Pc = pose.R_cw * P + pose.t_cw;
    if (Pc.z() <= 1e-6) continue;
    if (use_occlusion &&
        occludedByScene(c, P, planes, host_plane, boxes, -1)) {
      any_occluded = true;
      continue;
    }
    visible[i] = 1;
  }

  int best_start = -1;
  int best_len = 0;
  int cur_start = -1;
  int cur_len = 0;
  for (int i = 0; i < kSamples; ++i) {
    if (visible[i]) {
      if (cur_start < 0) {
        cur_start = i;
        cur_len = 0;
      }
      ++cur_len;
      if (cur_len > best_len) {
        best_len = cur_len;
        best_start = cur_start;
      }
    } else {
      cur_start = -1;
      cur_len = 0;
    }
  }
  if (best_len < 2) {
    if (occluded_out != nullptr) *occluded_out = any_occluded;
    return false;
  }

  const int best_end = best_start + best_len - 1;
  const double s0 = static_cast<double>(best_start) / (kSamples - 1);
  const double s1 = static_cast<double>(best_end) / (kSamples - 1);
  const Eigen::Vector3d P0 = line.p0 + s0 * (line.p1 - line.p0);
  const Eigen::Vector3d P1 = line.p0 + s1 * (line.p1 - line.p0);
  if (!projectPointFree(pose, P0, K, uv0) ||
      !projectPointFree(pose, P1, K, uv1)) {
    if (occluded_out != nullptr) *occluded_out = false;
    return false;
  }
  const bool inside0 =
      uv0->x() >= 0.0 && uv0->x() < K.width && uv0->y() >= 0.0 &&
      uv0->y() < K.height;
  const bool inside1 =
      uv1->x() >= 0.0 && uv1->x() < K.width && uv1->y() >= 0.0 &&
      uv1->y() < K.height;
  if (!clipSegmentToImage(uv0, uv1, K.width, K.height)) {
    if (occluded_out != nullptr) *occluded_out = false;
    return false;
  }
  if (occluded_out != nullptr) *occluded_out = any_occluded;
  *partial = !inside0 || !inside1 || s0 > 1e-9 || s1 < 1.0 - 1e-9;
  return true;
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

    Pose pose;
    Eigen::Vector3d center;
    const double deg = pi / 180.0;
    if (params_.traj_mode == TrajectoryMode::kCorridor) {
      // 沿 +z 前进，叠加横向/纵向摆动与 yaw/pitch/roll。
      center = Eigen::Vector3d(
          params_.corridor_sway_x * std::sin(2.0 * pi * t),
          params_.corridor_sway_y * std::sin(4.0 * pi * t),
          params_.traj_length * t);
      const double yaw = params_.yaw_amplitude_deg * deg * std::sin(2.0 * pi * t);
      const double pitch =
          params_.pitch_amplitude_deg * deg * std::sin(3.0 * pi * t);
      const double roll =
          params_.roll_amplitude_deg * deg * std::sin(4.0 * pi * t);
      // 相机到世界：yaw 绕 y，pitch 绕 x，roll 绕光轴 z。
      const Eigen::Matrix3d R_wc =
          Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix() *
          Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitX()).toRotationMatrix() *
          Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitZ()).toRotationMatrix();
      pose.R_cw = R_wc.transpose();
    } else {
      center = Eigen::Vector3d(
          params_.traj_center_x + params_.traj_length * (t - 0.5),
          params_.traj_y_sway * std::sin(pi * t),
          params_.traj_z_sway * std::sin(2.0 * pi * t));
      if (params_.traj_mode == TrajectoryMode::kForward) {
        // 相机坐标轴与世界对齐：x 向右，y 向上，z 向前。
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

  // std::normal_distribution 要求标准差为正；当对应噪声关闭时用占位值，
  // 并且不从该分布抽样。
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
  obstacles_.clear();
  point_obs_.clear();
  line_obs_.clear();
  point_obs_outlier_.clear();
  line_obs_outlier_.clear();
  stats_ = GenerationStats{};

  // ---------- 场景：点与线（与帧数无关） ----------
  std::vector<RoomPlane> room_planes;
  std::vector<RoomBox> room_boxes;
  std::vector<TexturePatch> texture_patches;
  std::vector<int> point_host_plane;
  std::vector<int> line_host_plane;
  const bool room_scene = params_.scene_mode == SceneMode::kRoom;

  if (room_scene) {
    const double hw = 0.5 * params_.corridor_width;
    const double hh = 0.5 * params_.corridor_height;
    const double len = params_.corridor_length;
    auto add_plane = [&](int axis, double value, int u_axis, int v_axis,
                         double u_min, double u_max, double v_min, double v_max,
                         double inward) {
      RoomPlane plane;
      plane.axis = axis;
      plane.value = value;
      plane.u_axis = u_axis;
      plane.v_axis = v_axis;
      plane.u_min = u_min;
      plane.u_max = u_max;
      plane.v_min = v_min;
      plane.v_max = v_max;
      plane.inward_sign = inward;
      plane.id = static_cast<int>(room_planes.size());
      room_planes.push_back(plane);
    };
    // 左右墙（面内 y x z）。
    add_plane(0, -hw, 1, 2, -hh, hh, 0.0, len, +1.0);
    add_plane(0, +hw, 1, 2, -hh, hh, 0.0, len, -1.0);
    // 地板 / 天花板（面内 x x z）。
    add_plane(1, -hh, 0, 2, -hw, hw, 0.0, len, +1.0);
    add_plane(1, +hh, 0, 2, -hw, hw, 0.0, len, -1.0);
    // 尽头墙。
    add_plane(2, len, 0, 1, -hw, hw, -hh, hh, -1.0);

    if (params_.num_obstacles > 0) {
      std::mt19937_64 rng_obs(params_.seed ^ kSeedObstacles);
      std::uniform_real_distribution<double> uni(0.0, 1.0);
      const double z_start = params_.corridor_z_start;
      const double lane = std::max(0.2, std::min(hw - 0.4, 1.0));
      for (int i = 0; i < params_.num_obstacles; ++i) {
        const double side = (i % 2 == 0) ? -1.0 : 1.0;
        const double xc = side * lane * (0.65 + 0.25 * uni(rng_obs));
        const double hx = 0.15 + 0.10 * uni(rng_obs);
        const double hz = 0.15 + 0.10 * uni(rng_obs);
        const double zc =
            z_start + (len - z_start) *
                          (static_cast<double>(i + 1) /
                           static_cast<double>(params_.num_obstacles + 1));
        RoomBox box;
        box.min = Eigen::Vector3d(std::max(-hw + 0.02, xc - hx), -hh,
                                  std::max(0.0, zc - hz));
        box.max = Eigen::Vector3d(std::min(hw - 0.02, xc + hx), hh,
                                  std::min(len, zc + hz));
        if (box.max.x() - box.min.x() < 0.05 ||
            box.max.z() - box.min.z() < 0.05) {
          continue;
        }
        box.id = static_cast<int>(room_boxes.size());
        room_boxes.push_back(box);
      }
    }
  }
  for (const RoomBox& box : room_boxes) {
    Box3D out;
    out.min = box.min;
    out.max = box.max;
    obstacles_.push_back(out);
  }

  if (room_scene && params_.texture_blank_regions > 0) {
    std::mt19937_64 rng_tex(params_.seed ^ kSeedTexture);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double total_area = 0.0;
    for (const RoomPlane& plane : room_planes) total_area += plane.area();
    std::uniform_real_distribution<double> pick(0.0, total_area);
    const double z_start = params_.corridor_z_start;
    for (int i = 0; i < params_.texture_blank_regions; ++i) {
      double r = pick(rng_tex);
      const RoomPlane* plane = &room_planes.back();
      for (const RoomPlane& candidate : room_planes) {
        r -= candidate.area();
        if (r <= 0.0) {
          plane = &candidate;
          break;
        }
      }
      double u_lo = plane->u_min;
      double u_hi = plane->u_max;
      double v_lo = plane->v_min;
      double v_hi = plane->v_max;
      if (plane->u_axis == 2) u_lo = std::max(u_lo, z_start);
      if (plane->v_axis == 2) v_lo = std::max(v_lo, z_start);
      const double span_u = u_hi - u_lo;
      const double span_v = v_hi - v_lo;
      const double size_u = std::min(span_u * 0.6, 0.8 + 1.0 * uni(rng_tex));
      const double size_v = std::min(span_v * 0.6, 0.8 + 1.0 * uni(rng_tex));
      if (span_u - size_u <= 1e-6 || span_v - size_v <= 1e-6) continue;
      TexturePatch patch;
      patch.plane_id = plane->id;
      patch.u_min = u_lo + (span_u - size_u) * uni(rng_tex);
      patch.u_max = patch.u_min + size_u;
      patch.v_min = v_lo + (span_v - size_v) * uni(rng_tex);
      patch.v_max = patch.v_min + size_v;
      texture_patches.push_back(patch);
    }
  }
  stats_.texture_patches = static_cast<int>(texture_patches.size());

  {
    std::mt19937_64 rng(params_.seed ^ kSeedPoints);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    points_gt_.reserve(params_.num_points);
    point_host_plane.reserve(params_.num_points);
    if (room_scene) {
      const double z_start = params_.corridor_z_start;
      const int need = std::max(2, params_.min_observations);
      double total_area = 0.0;
      for (const RoomPlane& plane : room_planes) total_area += plane.area();
      std::uniform_real_distribution<double> pick(0.0, total_area);
      const int max_tries = std::max(10000, params_.num_points * 400);
      int tries = 0;
      while (static_cast<int>(points_gt_.size()) < params_.num_points &&
             tries < max_tries) {
        ++tries;
        double r = pick(rng);
        const RoomPlane* plane = &room_planes.back();
        for (const RoomPlane& candidate : room_planes) {
          r -= candidate.area();
          if (r <= 0.0) {
            plane = &candidate;
            break;
          }
        }
        double u_lo = plane->u_min;
        double u_hi = plane->u_max;
        double v_lo = plane->v_min;
        double v_hi = plane->v_max;
        if (plane->u_axis == 2) u_lo = std::max(u_lo, z_start);
        if (plane->v_axis == 2) v_lo = std::max(v_lo, z_start);
        if (u_hi <= u_lo || v_hi <= v_lo) continue;
        std::uniform_real_distribution<double> du(u_lo, u_hi);
        std::uniform_real_distribution<double> dv(v_lo, v_hi);
        const double u = du(rng);
        const double v = dv(rng);
        bool in_blank = false;
        for (const TexturePatch& patch : texture_patches) {
          if (patch.plane_id == plane->id && u >= patch.u_min &&
              u <= patch.u_max && v >= patch.v_min && v <= patch.v_max) {
            in_blank = true;
            break;
          }
        }
        if (in_blank && uni(rng) < params_.texture_blank_reject) {
          ++stats_.texture_rejections;
          continue;
        }
        const Eigen::Vector3d P = roomPlanePoint(*plane, u, v, 0.01);
        int visible_frames = 0;
        for (const Pose& pose : poses_gt_) {
          Eigen::Vector2d uv;
          if (pointObserved(pose, P, room_planes, plane->id, room_boxes,
                            params_.occlusion, params_.K, &uv)) {
            ++visible_frames;
            if (visible_frames >= need) break;
          }
        }
        if (visible_frames < need) continue;
        points_gt_.push_back(P);
        point_host_plane.push_back(plane->id);
      }
    } else {
      std::uniform_real_distribution<double> dist_x(params_.box_min.x(),
                                                    params_.box_max.x());
      std::uniform_real_distribution<double> dist_y(params_.box_min.y(),
                                                    params_.box_max.y());
      std::uniform_real_distribution<double> dist_z(params_.box_min.z(),
                                                    params_.box_max.z());
      for (int i = 0; i < params_.num_points; ++i) {
        points_gt_.emplace_back(dist_x(rng), dist_y(rng), dist_z(rng));
      }
      point_host_plane.assign(points_gt_.size(), -1);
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
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const Eigen::Vector3d bmin = params_.box_min;
    const Eigen::Vector3d bmax = params_.box_max;
    const Eigen::Vector3d bsize = bmax - bmin;
    const double len_min = std::max(0.05, params_.line_length_min);
    const double len_max = params_.line_length_max > len_min
                               ? params_.line_length_max
                               : bsize.norm();
    lines_gt_.reserve(params_.num_lines);

    if (room_scene) {
      // 真实走廊：结构线沿墙面边缘/面内方向，杂乱线也在表面上。
      const double z_start = params_.corridor_z_start;
      const int need = std::max(2, params_.min_observations);
      const double pi = std::acos(-1.0);
      double total_area = 0.0;
      for (const RoomPlane& plane : room_planes) total_area += plane.area();
      std::uniform_real_distribution<double> pick(0.0, total_area);
      const int max_attempts = std::max(20000, params_.num_lines * 800);
      int attempts = 0;
      while (static_cast<int>(lines_gt_.size()) < params_.num_lines &&
             attempts < max_attempts) {
        ++attempts;
        double r = pick(rng);
        const RoomPlane* plane = &room_planes.back();
        for (const RoomPlane& candidate : room_planes) {
          r -= candidate.area();
          if (r <= 0.0) {
            plane = &candidate;
            break;
          }
        }
        double u_lo = plane->u_min;
        double u_hi = plane->u_max;
        double v_lo = plane->v_min;
        double v_hi = plane->v_max;
        if (plane->u_axis == 2) u_lo = std::max(u_lo, z_start);
        if (plane->v_axis == 2) v_lo = std::max(v_lo, z_start);
        const double span_u = u_hi - u_lo;
        const double span_v = v_hi - v_lo;
        if (span_u <= 1e-6 || span_v <= 1e-6) continue;

        const bool clutter = uni(rng) < params_.line_clutter_ratio;
        double u0 = 0.0;
        double u1 = 0.0;
        double v0 = 0.0;
        double v1 = 0.0;
        if (!clutter && uni(rng) < 0.5) {
          // 沿墙面边缘取一小段。
          const int edge = std::min(3, static_cast<int>(uni(rng) * 4.0));
          if (edge < 2) {
            const double uc = (edge == 0) ? u_lo : u_hi;
            const double hi = std::min(len_max, span_v - 1e-6);
            if (hi <= len_min) continue;
            std::uniform_real_distribution<double> ld(len_min, hi);
            const double len = ld(rng);
            std::uniform_real_distribution<double> pos(v_lo, v_hi - len);
            const double vs = pos(rng);
            u0 = uc;
            u1 = uc;
            v0 = vs;
            v1 = vs + len;
          } else {
            const double vc = (edge == 2) ? v_lo : v_hi;
            const double hi = std::min(len_max, span_u - 1e-6);
            if (hi <= len_min) continue;
            std::uniform_real_distribution<double> ld(len_min, hi);
            const double len = ld(rng);
            std::uniform_real_distribution<double> pos(u_lo, u_hi - len);
            const double us = pos(rng);
            u0 = us;
            u1 = us + len;
            v0 = vc;
            v1 = vc;
          }
        } else {
          // 面内直线；杂乱线用任意面内方向。
          double du = 0.0;
          double dv = 0.0;
          if (clutter) {
            const double theta = 2.0 * pi * uni(rng);
            du = std::cos(theta);
            dv = std::sin(theta);
          } else if (uni(rng) < 0.5) {
            du = 1.0;
          } else {
            dv = 1.0;
          }
          if (len_max <= len_min) continue;
          std::uniform_real_distribution<double> ld(len_min, len_max);
          const double len = ld(rng);
          const double mu = 0.5 * len * std::abs(du);
          const double mv = 0.5 * len * std::abs(dv);
          if (span_u <= 2.0 * mu + 1e-9 || span_v <= 2.0 * mv + 1e-9) {
            continue;
          }
          std::uniform_real_distribution<double> pu(u_lo + mu, u_hi - mu);
          std::uniform_real_distribution<double> pv(v_lo + mv, v_hi - mv);
          const double uc = pu(rng);
          const double vc = pv(rng);
          u0 = uc - 0.5 * len * du;
          u1 = uc + 0.5 * len * du;
          v0 = vc - 0.5 * len * dv;
          v1 = vc + 0.5 * len * dv;
        }

        Line3D line;
        line.p0 = roomPlanePoint(*plane, u0, v0, 0.01);
        line.p1 = roomPlanePoint(*plane, u1, v1, 0.01);
        int visible_frames = 0;
        for (const Pose& pose : poses_gt_) {
          Eigen::Vector2d uv0;
          Eigen::Vector2d uv1;
          bool partial = false;
          if (!lineFrameEndpoints(pose, line, room_planes, plane->id, room_boxes,
                                  params_.occlusion, params_.K, &uv0, &uv1,
                                  &partial)) {
            continue;
          }
          if ((uv1 - uv0).norm() >= params_.min_line_pixel_length) {
            ++visible_frames;
            if (visible_frames >= need) break;
          }
        }
        if (visible_frames < need) continue;
        lines_gt_.push_back(line);
        line_host_plane.push_back(plane->id);
      }
    } else if (params_.scene_mode == SceneMode::kCorridor) {
      // 结构化房间：表面结构线 + 一定比例的随机杂乱线。
      std::normal_distribution<double> normal(0.0, 1.0);
      auto randomUnit = [&]() {
        Eigen::Vector3d v;
        do {
          v = Eigen::Vector3d(normal(rng), normal(rng), normal(rng));
        } while (v.norm() < 1e-9);
        return v.normalized();
      };
      const int max_tries = std::max(10000, params_.num_lines * 100);
      int structural_i = 0;
      int tries = 0;
      while (static_cast<int>(lines_gt_.size()) < params_.num_lines &&
             tries < max_tries) {
        ++tries;
        Line3D line;
        if (uni(rng) < params_.line_clutter_ratio) {
          std::uniform_real_distribution<double> len_dist(len_min, len_max);
          const double len = len_dist(rng);
          const Eigen::Vector3d dir = randomUnit();
          const Eigen::Vector3d center(
              bmin.x() + bsize.x() * uni(rng),
              bmin.y() + bsize.y() * uni(rng),
              bmin.z() + bsize.z() * uni(rng));
          const Eigen::Vector3d half = 0.5 * len * dir;
          line.p0 = center - half;
          line.p1 = center + half;
          bool inside = true;
          for (int k = 0; k < 3; ++k) {
            if (line.p0[k] < bmin[k] || line.p0[k] > bmax[k] ||
                line.p1[k] < bmin[k] || line.p1[k] > bmax[k]) {
              inside = false;
              break;
            }
          }
          if (!inside) continue;
        } else {
          const int i = structural_i++;
          const int surface = i % 6;
          const int dir_choice = (i / 6) % 2;
          int normal_axis = 2;
          int d1 = 1;
          int d2 = 0;
          if (surface == 0 || surface == 1) {
            normal_axis = 2;
            d1 = 1;
            d2 = 0;
          } else if (surface == 2 || surface == 3) {
            normal_axis = 1;
            d1 = 0;
            d2 = 2;
          } else {
            normal_axis = 0;
            d1 = 1;
            d2 = 2;
          }
          const int dir_axis = (dir_choice == 0) ? d1 : d2;
          const double max_len = bsize[dir_axis];
          const double lo = std::min(len_min, max_len * 0.9);
          const double hi = std::min(len_max, max_len * 0.9);
          if (hi <= lo) continue;
          std::uniform_real_distribution<double> len_dist(lo, hi);
          const double len = len_dist(rng);

          Eigen::Vector3d center;
          if (surface == 0 || surface == 3 || surface == 5) {
            center[normal_axis] = bmax[normal_axis] - 0.1;
          } else {
            center[normal_axis] = bmin[normal_axis] + 0.1;
          }
          for (int k = 0; k < 3; ++k) {
            if (k == normal_axis) continue;
            if (k == dir_axis) {
              center[k] = bmin[k] + 0.5 * len + (bsize[k] - len) * uni(rng);
            } else {
              center[k] = bmin[k] + bsize[k] * uni(rng);
            }
          }
          Eigen::Vector3d half = Eigen::Vector3d::Zero();
          half[dir_axis] = 0.5 * len;
          line.p0 = center - half;
          line.p1 = center + half;
        }
        lines_gt_.push_back(line);
      }
    } else {
      const int max_attempts = std::max(10000, params_.num_lines * 400);
      int attempts = 0;
      while (static_cast<int>(lines_gt_.size()) < params_.num_lines &&
             attempts < max_attempts) {
        ++attempts;
        Line3D line;
        if (params_.line_dir_mode == LineDirectionMode::kAxis) {
          const double r = uni(rng);
          int axis = 2;
          if (r < 0.5) {
            axis = 2;  // z，沿轨迹方向
          } else if (r < 0.8) {
            axis = 1;  // y，竖直方向
          } else {
            axis = 0;  // x
          }
          const double max_len = bsize[axis];
          const double lo = std::min(len_min, max_len * 0.9);
          const double hi = std::min(len_max, max_len * 0.9);
          if (hi <= lo) continue;
          std::uniform_real_distribution<double> len_dist(lo, hi);
          const double len = len_dist(rng);
          Eigen::Vector3d center;
          center[axis] =
              bmin[axis] + 0.5 * len + (bsize[axis] - len) * uni(rng);
          for (int k = 0; k < 3; ++k) {
            if (k == axis) continue;
            center[k] = bmin[k] + bsize[k] * uni(rng);
          }
          const double sign = uni(rng) < 0.5 ? -1.0 : 1.0;
          Eigen::Vector3d half = Eigen::Vector3d::Zero();
          half[axis] = 0.5 * len * sign;
          line.p0 = center - half;
          line.p1 = center + half;
        } else {
          line.p0 = Eigen::Vector3d(dist_x(rng), dist_y(rng), dist_z(rng));
          line.p1 = Eigen::Vector3d(dist_x(rng), dist_y(rng), dist_z(rng));
          const double len = line.length();
          if (len < len_min) continue;
          if (params_.line_length_max > 0.0 && len > len_max) continue;
        }
        lines_gt_.push_back(line);
      }
    }
    if (!room_scene) {
      line_host_plane.assign(lines_gt_.size(), -1);
    }
    stats_.lines_complete =
        static_cast<int>(lines_gt_.size()) == params_.num_lines;
  }

  // ---------- 观测：点 ----------
  {
    std::mt19937_64 rng_pixel(params_.seed ^ kSeedPointPixel);
    std::mt19937_64 rng_track(params_.seed ^ kSeedPointTrack);
    std::mt19937_64 rng_outlier(params_.seed ^ kSeedPointOutlier);
    std::uniform_real_distribution<double> uni_track(0.0, 1.0);
    std::uniform_real_distribution<double> uni_outlier(0.0, 1.0);
    const double point_noise = params_.point_pixel_noise >= 0.0
                                   ? params_.point_pixel_noise
                                   : params_.pixel_noise;
    const bool use_pixel_noise = point_noise > 0.0;
    const bool use_track_loss = params_.point_track_loss_prob > 0.0;
    const bool use_outlier = params_.point_outlier_ratio > 0.0;
    std::normal_distribution<double> pixel(0.0,
                                           use_pixel_noise ? point_noise : 1.0);
    std::normal_distribution<double> gross(
        0.0, params_.point_outlier_px > 0.0 ? params_.point_outlier_px : 1.0);
    std::vector<char> tracked(points_gt_.size(), 1);

    for (int f = 0; f < static_cast<int>(poses_gt_.size()); ++f) {
      for (int pid = 0; pid < static_cast<int>(points_gt_.size()); ++pid) {
        Eigen::Vector2d uv;
        if (room_scene) {
          if (!projectPointFree(poses_gt_[f], points_gt_[pid], params_.K,
                                &uv)) {
            continue;
          }
          if (uv.x() < 0.0 || uv.x() >= params_.K.width || uv.y() < 0.0 ||
              uv.y() >= params_.K.height) {
            continue;
          }
          if (params_.occlusion) {
            const int host = pid < static_cast<int>(point_host_plane.size())
                                 ? point_host_plane[pid]
                                 : -1;
            if (occludedByScene(poses_gt_[f].cameraCenter(), points_gt_[pid],
                                room_planes, host, room_boxes, -1)) {
              ++stats_.point_occlusion_rejections;
              continue;
            }
          }
        } else {
          if (!projectPoint(poses_gt_[f], points_gt_[pid], uv)) continue;
        }

        // 两状态跟踪：丢失后连续跳过，恢复时重新出现。
        if (use_track_loss) {
          if (tracked[pid]) {
            if (uni_track(rng_track) < params_.point_track_loss_prob) {
              tracked[pid] = 0;
            }
          } else if (uni_track(rng_track) <
                     params_.point_track_recover_prob) {
            tracked[pid] = 1;
          } else {
            continue;
          }
        }

        if (use_pixel_noise) {
          uv += Eigen::Vector2d(pixel(rng_pixel), pixel(rng_pixel));
        }
        bool outlier = false;
        if (use_outlier &&
            uni_outlier(rng_outlier) < params_.point_outlier_ratio) {
          uv += Eigen::Vector2d(gross(rng_outlier), gross(rng_outlier));
          outlier = true;
          ++stats_.point_outliers;
        }
        point_obs_.push_back({f, pid, uv});
        point_obs_outlier_.push_back(outlier ? 1 : 0);
      }
    }
  }

  // 可选地丢弃一部分点观测，使点轨迹变短/变弱，让纯点问题成为瓶颈。
  if (params_.point_obs_keep_ratio < 1.0) {
    std::mt19937_64 rng_drop(params_.seed ^ kSeedPointDrop);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double ratio =
        std::max(0.0, std::min(1.0, params_.point_obs_keep_ratio));
    std::vector<PointObservation> kept;
    std::vector<char> kept_flags;
    kept.reserve(point_obs_.size());
    kept_flags.reserve(point_obs_.size());
    for (size_t i = 0; i < point_obs_.size(); ++i) {
      if (uni(rng_drop) < ratio) {
        kept.push_back(point_obs_[i]);
        kept_flags.push_back(point_obs_outlier_[i]);
      }
    }
    point_obs_.swap(kept);
    point_obs_outlier_.swap(kept_flags);
  }

  // ---------- 观测：线 ----------
  {
    std::mt19937_64 rng_pixel(params_.seed ^ kSeedLinePixel);
    std::mt19937_64 rng_track(params_.seed ^ kSeedLineTrack);
    std::mt19937_64 rng_outlier(params_.seed ^ kSeedLineOutlier);
    std::uniform_real_distribution<double> uni_track(0.0, 1.0);
    std::uniform_real_distribution<double> uni_outlier(0.0, 1.0);
    const double line_noise = params_.line_pixel_noise >= 0.0
                                  ? params_.line_pixel_noise
                                  : params_.pixel_noise;
    const bool use_pixel_noise = line_noise > 0.0;
    const bool use_aniso =
        params_.line_perp_noise >= 0.0 || params_.line_along_noise >= 0.0;
    const bool use_track_loss = params_.line_track_loss_prob > 0.0;
    const bool use_outlier = params_.line_outlier_ratio > 0.0;
    std::normal_distribution<double> pixel(0.0,
                                           use_pixel_noise ? line_noise : 1.0);
    std::normal_distribution<double> gross(
        0.0, params_.line_outlier_px > 0.0 ? params_.line_outlier_px : 1.0);
    std::vector<char> tracked(lines_gt_.size(), 1);

    for (int f = 0; f < static_cast<int>(poses_gt_.size()); ++f) {
      for (int lid = 0; lid < static_cast<int>(lines_gt_.size()); ++lid) {
        Eigen::Vector2d uv0, uv1;
        bool partial = false;
        if (room_scene) {
          const int host = lid < static_cast<int>(line_host_plane.size())
                               ? line_host_plane[lid]
                               : -1;
          bool occluded = false;
          if (!lineFrameEndpoints(poses_gt_[f], lines_gt_[lid], room_planes,
                                  host, room_boxes, params_.occlusion,
                                  params_.K, &uv0, &uv1, &partial, &occluded)) {
            if (occluded) ++stats_.line_occlusion_rejections;
            continue;
          }
          if ((uv1 - uv0).norm() < params_.min_line_pixel_length) continue;
        } else {
          if (!projectSegment(poses_gt_[f], lines_gt_[lid], uv0, uv1)) {
            continue;
          }
          if ((uv1 - uv0).norm() < params_.min_line_pixel_length) continue;
        }

        if (use_track_loss) {
          if (tracked[lid]) {
            if (uni_track(rng_track) < params_.line_track_loss_prob) {
              tracked[lid] = 0;
            }
          } else if (uni_track(rng_track) <
                     params_.line_track_recover_prob) {
            tracked[lid] = 1;
          } else {
            continue;
          }
        }
        if (partial) ++stats_.line_partial_observations;

        if (use_aniso) {
          Eigen::Vector2d t = uv1 - uv0;
          const double len = t.norm();
          if (len > 1e-9) {
            t /= len;
            const Eigen::Vector2d n(-t.y(), t.x());
            const double perp_sigma = params_.line_perp_noise >= 0.0
                                          ? params_.line_perp_noise
                                          : line_noise;
            const double along_sigma = params_.line_along_noise >= 0.0
                                           ? params_.line_along_noise
                                           : line_noise;
            std::normal_distribution<double> perp_dist(
                0.0, std::max(1e-9, perp_sigma));
            std::normal_distribution<double> along_dist(
                0.0, std::max(1e-9, along_sigma));
            const double perp_shift = perp_dist(rng_pixel);
            uv0 += perp_shift * n + along_dist(rng_pixel) * t;
            uv1 += perp_shift * n + along_dist(rng_pixel) * t;
          }
        } else if (use_pixel_noise) {
          uv0 += Eigen::Vector2d(pixel(rng_pixel), pixel(rng_pixel));
          uv1 += Eigen::Vector2d(pixel(rng_pixel), pixel(rng_pixel));
        }

        bool outlier = false;
        if (use_outlier &&
            uni_outlier(rng_outlier) < params_.line_outlier_ratio) {
          const Eigen::Vector2d shift(gross(rng_outlier),
                                      gross(rng_outlier));
          uv0 += shift;
          uv1 += shift;
          outlier = true;
          ++stats_.line_outliers;
        }

        const Eigen::Vector3d h0(uv0.x(), uv0.y(), 1.0);
        const Eigen::Vector3d h1(uv1.x(), uv1.y(), 1.0);
        Eigen::Vector3d lvec = h0.cross(h1);
        const double norm = std::hypot(lvec.x(), lvec.y());
        if (norm < 1e-12) continue;
        lvec /= norm;
        line_obs_.push_back({f, lid, lvec, uv0, uv1});
        line_obs_outlier_.push_back(outlier ? 1 : 0);
      }
    }
  }

  // ---------- 统计 ----------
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
    if (open("obstacles.txt", ofs)) {
      for (int i = 0; i < static_cast<int>(obstacles_.size()); ++i) {
        const Box3D& b = obstacles_[i];
        ofs << i << " " << b.min.x() << " " << b.min.y() << " " << b.min.z()
            << " " << b.max.x() << " " << b.max.y() << " " << b.max.z()
            << "\n";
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
    if (open("outliers.txt", ofs)) {
      for (size_t i = 0; i < point_obs_.size(); ++i) {
        if (i < point_obs_outlier_.size() && point_obs_outlier_[i]) {
          ofs << "point " << point_obs_[i].frame_id << " "
              << point_obs_[i].point_id << "\n";
        }
      }
      for (size_t i = 0; i < line_obs_.size(); ++i) {
        if (i < line_obs_outlier_.size() && line_obs_outlier_[i]) {
          ofs << "line " << line_obs_[i].frame_id << " "
              << line_obs_[i].line_id << "\n";
        }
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
      ofs << "point_pixel_noise " << params_.point_pixel_noise << "\n";
      ofs << "line_pixel_noise " << params_.line_pixel_noise << "\n";
      ofs << "scene_mode ";
      if (params_.scene_mode == SceneMode::kRoom) {
        ofs << "room";
      } else if (params_.scene_mode == SceneMode::kCorridor) {
        ofs << "corridor";
      } else {
        ofs << "box";
      }
      ofs << "\n";
      ofs << "line_dir_mode "
          << (params_.line_dir_mode == LineDirectionMode::kAxis ? "axis"
                                                                : "random")
          << "\n";
      ofs << "line_length_min " << params_.line_length_min << "\n";
      ofs << "line_length_max " << params_.line_length_max << "\n";
      ofs << "line_clutter_ratio " << params_.line_clutter_ratio << "\n";
      ofs << "point_obs_keep_ratio " << params_.point_obs_keep_ratio << "\n";
      ofs << "box_min " << params_.box_min.x() << " " << params_.box_min.y()
          << " " << params_.box_min.z() << "\n";
      ofs << "box_max " << params_.box_max.x() << " " << params_.box_max.y()
          << " " << params_.box_max.z() << "\n";
      ofs << "traj_center_x " << params_.traj_center_x << "\n";
      ofs << "traj_length " << params_.traj_length << "\n";
      ofs << "traj_y_sway " << params_.traj_y_sway << "\n";
      ofs << "traj_z_sway " << params_.traj_z_sway << "\n";
      ofs << "traj_mode ";
      if (params_.traj_mode == TrajectoryMode::kCorridor) {
        ofs << "corridor";
      } else if (params_.traj_mode == TrajectoryMode::kForward) {
        ofs << "forward";
      } else {
        ofs << "lookat";
      }
      ofs << "\n";
      ofs << "corridor_width " << params_.corridor_width << "\n";
      ofs << "corridor_height " << params_.corridor_height << "\n";
      ofs << "corridor_length " << params_.corridor_length << "\n";
      ofs << "corridor_z_start " << params_.corridor_z_start << "\n";
      ofs << "corridor_sway_x " << params_.corridor_sway_x << "\n";
      ofs << "corridor_sway_y " << params_.corridor_sway_y << "\n";
      ofs << "yaw_amplitude_deg " << params_.yaw_amplitude_deg << "\n";
      ofs << "pitch_amplitude_deg " << params_.pitch_amplitude_deg << "\n";
      ofs << "roll_amplitude_deg " << params_.roll_amplitude_deg << "\n";
      ofs << "num_obstacles " << params_.num_obstacles << "\n";
      ofs << "occlusion " << (params_.occlusion ? 1 : 0) << "\n";
      ofs << "point_outlier_ratio " << params_.point_outlier_ratio << "\n";
      ofs << "line_outlier_ratio " << params_.line_outlier_ratio << "\n";
      ofs << "point_outlier_px " << params_.point_outlier_px << "\n";
      ofs << "line_outlier_px " << params_.line_outlier_px << "\n";
      ofs << "point_track_loss_prob " << params_.point_track_loss_prob
          << "\n";
      ofs << "point_track_recover_prob " << params_.point_track_recover_prob
          << "\n";
      ofs << "line_track_loss_prob " << params_.line_track_loss_prob << "\n";
      ofs << "line_track_recover_prob " << params_.line_track_recover_prob
          << "\n";
      ofs << "line_perp_noise " << params_.line_perp_noise << "\n";
      ofs << "line_along_noise " << params_.line_along_noise << "\n";
      ofs << "texture_blank_regions " << params_.texture_blank_regions << "\n";
      ofs << "texture_blank_reject " << params_.texture_blank_reject << "\n";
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
      ofs << "point_occlusion_rejections "
          << stats_.point_occlusion_rejections << "\n";
      ofs << "line_occlusion_rejections "
          << stats_.line_occlusion_rejections << "\n";
      ofs << "line_partial_observations "
          << stats_.line_partial_observations << "\n";
      ofs << "point_outliers " << stats_.point_outliers << "\n";
      ofs << "line_outliers " << stats_.line_outliers << "\n";
      ofs << "texture_rejections " << stats_.texture_rejections << "\n";
      ofs << "texture_patches " << stats_.texture_patches << "\n";
      ofs << "points_complete " << (stats_.points_complete ? 1 : 0) << "\n";
      ofs << "lines_complete " << (stats_.lines_complete ? 1 : 0) << "\n";
      ofs << "obstacles " << obstacles_.size() << "\n";
    }
  }

  return ok;
}

}  // namespace pwmp
