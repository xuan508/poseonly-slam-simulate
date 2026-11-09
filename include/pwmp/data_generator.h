#ifndef PWMP_DATA_GENERATOR_H_
#define PWMP_DATA_GENERATOR_H_

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "pwmp/types.h"

namespace pwmp {

enum class TrajectoryMode {
  kForward = 0,  // camera axes fixed, looking along world +z
  kLookAt = 1,   // camera looks at look_at
};

struct GeneratorParams {
  int num_frames = 50;
  int num_points = 200;
  int num_lines = 50;

  double pixel_noise = 1.0;    // pixel noise std (px) on point and line endpoints
  double rot_noise_deg = 1.0;  // initial pose rotation noise std (deg)
  double trans_noise = 0.05;   // initial pose camera-center noise std (m)
  uint64_t seed = 42;

  // Used only for statistics (usable feature counts), not for dropping features.
  int min_observations = 2;
  double min_line_pixel_length = 20.0;

  // Scene box for points and line endpoints.
  Eigen::Vector3d box_min{-2.0, -1.0, 3.0};
  Eigen::Vector3d box_max{2.0, 1.0, 8.0};

  // Camera center x in [center - length/2, center + length/2], y sways by sin, z = 0.
  double traj_center_x = 0.0;
  double traj_length = 8.0;
  double traj_y_sway = 0.1;
  TrajectoryMode traj_mode = TrajectoryMode::kForward;
  Eigen::Vector3d look_at{0.0, 0.0, 5.5};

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
  int usable_points = 0;  // observations >= min_observations
  int usable_lines = 0;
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
  std::vector<PointObservation> point_obs_;
  std::vector<LineObservation> line_obs_;
  GenerationStats stats_;
};

}  // namespace pwmp

#endif  // PWMP_DATA_GENERATOR_H_
