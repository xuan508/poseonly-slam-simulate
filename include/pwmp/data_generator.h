#ifndef PWMP_DATA_GENERATOR_H_
#define PWMP_DATA_GENERATOR_H_

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "pwmp/types.h"

namespace pwmp {

enum class TrajectoryMode {
  kForward = 0,   // 相机坐标轴固定，沿 x 横移（旧的 sweep 行为）
  kLookAt = 1,    // 相机朝向 look_at 点
  kCorridor = 2,  // 沿 +z 前进，并叠加 yaw/pitch/roll 摆动
};

enum class LineDirectionMode {
  kRandom = 0,  // 均匀随机的 3D 方向（box 模式）
  kAxis = 1,    // 轴对齐的长线段（box 模式）
};

enum class SceneMode {
  kBox = 0,       // 在盒内随机生成点/线（旧行为）
  kCorridor = 1,  // 在盒各表面上生成结构化线段（旧的 surface 行为）
  kRoom = 2,      // 真正的走廊：相机在内部，点/线贴在表面，有遮挡
};

struct GeneratorParams {
  int num_frames = 50;
  int num_points = 200;
  int num_lines = 50;

  double pixel_noise = 1.0;    // 点坐标与线段端点的像素噪声标准差 (px)
  // 可选的按特征类型噪声覆盖；<0 表示使用 pixel_noise。
  double point_pixel_noise = -1.0;
  double line_pixel_noise = -1.0;
  double rot_noise_deg = 1.0;  // 初始位姿旋转噪声标准差 (deg)
  double trans_noise = 0.05;   // 初始位姿光心平移噪声标准差 (m)
  uint64_t seed = 42;

  SceneMode scene_mode = SceneMode::kBox;
  LineDirectionMode line_dir_mode = LineDirectionMode::kRandom;
  double line_length_min = 0.3;
  double line_length_max = 1.5;  // 0 表示 box 随机模式下不做约束
  // 走廊模式中随机杂乱线所占比例（其余为表面结构线）。
  double line_clutter_ratio = 0.3;

  // 只保留这一比例的点观测（1.0 = 全部）。短/弱的点轨迹会让纯点问题
  // 成为瓶颈。
  double point_obs_keep_ratio = 1.0;

  // 仅用于统计（可用特征数），不用于丢弃特征。
  int min_observations = 2;
  double min_line_pixel_length = 20.0;

  // 点与线段端点所在的场景盒。
  Eigen::Vector3d box_min{-2.0, -1.0, 3.0};
  Eigen::Vector3d box_max{2.0, 1.0, 8.0};

  // 光心 x 在 traj_length 上线性扫过；y、z 按平滑正弦变化。z 的摆动故意
  // 让 x-z 轨迹弯曲，使其不是直线。
  double traj_center_x = 0.0;
  double traj_length = 8.0;
  double traj_y_sway = 0.1;
  double traj_z_sway = 1.0;
  TrajectoryMode traj_mode = TrajectoryMode::kForward;
  Eigen::Vector3d look_at{0.0, 0.0, 5.5};

  // ---------- kRoom / kCorridor 场景与轨迹 ----------
  // 走廊截面与长度（世界系：x 右、y 上、z 前）。
  double corridor_width = 3.0;    // x 方向宽度
  double corridor_height = 2.6;   // y 方向高度
  double corridor_length = 12.0;  // z 方向长度
  double corridor_z_start = 1.0;  // 特征采样从该 z 开始
  double corridor_sway_x = 0.3;   // 前向轨迹的横向摆幅
  double corridor_sway_y = 0.1;   // 前向轨迹的纵向摆幅
  double yaw_amplitude_deg = 4.0;
  double pitch_amplitude_deg = 2.0;
  double roll_amplitude_deg = 1.0;
  int num_obstacles = 2;  // 走廊内的立柱数量（用于产生遮挡）
  bool occlusion = true;  // 是否做射线遮挡测试

  // ---------- 观测层真实化（默认关闭，保持几何基线不变） ----------
  // 外点：按比例给点观测/线观测注入大误差。
  double point_outlier_ratio = 0.0;
  double line_outlier_ratio = 0.0;
  double point_outlier_px = 30.0;
  double line_outlier_px = 30.0;
  // 轨迹丢失：可见帧上的两状态 Markov 过程（丢失/恢复），产生成片缺口。
  double point_track_loss_prob = 0.0;
  double point_track_recover_prob = 0.2;
  double line_track_loss_prob = 0.0;
  double line_track_recover_prob = 0.2;
  // 线端点噪声：<0 表示沿用各向同性 line_pixel_noise。
  // perp 是整条线的共同法向偏移；along 是端点沿线的独立滑动。
  double line_perp_noise = -1.0;
  double line_along_noise = -1.0;
  // 局部低纹理：在若干表面矩形内以一定概率拒绝点采样。
  int texture_blank_regions = 0;
  double texture_blank_reject = 0.9;

  CameraIntrinsics K;
};

struct GenerationStats {
  int point_observations = 0;
  int line_observations = 0;
  int min_point_obs = 0;
  int max_point_obs = 0;
  int min_line_obs = 0;
  int max_line_obs = 0;
  int points_with_obs = 0;
  int lines_with_obs = 0;
  int usable_points = 0;  // 观测数 >= min_observations
  int usable_lines = 0;
  int point_occlusion_rejections = 0;
  int line_occlusion_rejections = 0;
  int line_partial_observations = 0;
  int point_outliers = 0;
  int line_outliers = 0;
  int texture_rejections = 0;
  int texture_patches = 0;
  bool points_complete = true;
  bool lines_complete = true;
};

class DataGenerator {
 public:
  explicit DataGenerator(const GeneratorParams& params);

  void generate();
  bool save(const std::string& dir) const;

  const GeneratorParams& params() const { return params_; }
  const std::vector<Pose>& posesGroundTruth() const { return poses_gt_; }
  const std::vector<Pose>& posesInitial() const { return poses_init_; }
  const std::vector<Eigen::Vector3d>& pointsGroundTruth() const { return points_gt_; }
  const std::vector<Line3D>& linesGroundTruth() const { return lines_gt_; }
  const std::vector<Box3D>& obstacleBoxes() const { return obstacles_; }
  const std::vector<PointObservation>& pointObservations() const { return point_obs_; }
  const std::vector<LineObservation>& lineObservations() const { return line_obs_; }
  const GenerationStats& stats() const { return stats_; }

 private:
  std::vector<Pose> generateTrajectory() const;
  void addPoseNoise(std::mt19937_64& rng, std::vector<Pose>& poses) const;

  bool projectPoint(const Pose& pose, const Eigen::Vector3d& Pw,
                    Eigen::Vector2d& uv) const;
  bool projectSegment(const Pose& pose, const Line3D& line,
                      Eigen::Vector2d& uv0, Eigen::Vector2d& uv1) const;

  GeneratorParams params_;
  std::vector<Pose> poses_gt_;
  std::vector<Pose> poses_init_;
  std::vector<Eigen::Vector3d> points_gt_;
  std::vector<Line3D> lines_gt_;
  std::vector<Box3D> obstacles_;
  std::vector<PointObservation> point_obs_;
  std::vector<LineObservation> line_obs_;
  std::vector<char> point_obs_outlier_;
  std::vector<char> line_obs_outlier_;
  GenerationStats stats_;
};

}  // namespace pwmp

#endif  // PWMP_DATA_GENERATOR_H_
