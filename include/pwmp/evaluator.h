#ifndef PWMP_EVALUATOR_H_
#define PWMP_EVALUATOR_H_

#include <vector>

#include <Eigen/Core>

#include "pwmp/types.h"

namespace pwmp {

struct PoseMetrics {
  bool ok = false;
  double ape_aligned_rmse = 0.0;
  // 相似变换对齐后的 APE（尺度自由）：把轨迹形状误差与 gauge 引入的
  // 尺度误差分离开。
  double ape_sim_aligned_rmse = 0.0;
  double along_track_rmse = 0.0;  // 相似对齐后的沿轨方向误差
  double cross_track_rmse = 0.0;
  double ape_unaligned_rmse = 0.0;
  double rot_mean_deg = 0.0;
  double rot_max_deg = 0.0;
};

struct PointMetrics {
  int count = 0;
  double mean = 0.0;
  double rmse = 0.0;
  double max = 0.0;
  double rmse_aligned = 0.0;  // SE(3) 对齐后的点云误差，尺度固定为 1
};

struct LineMetrics {
  int count = 0;
  double dir_mean_rad = 0.0;
  double dir_max_rad = 0.0;
  double dist_mean_m = 0.0;
  double dist_max_m = 0.0;
};

PoseMetrics evaluatePoses(const std::vector<Pose>& est,
                          const std::vector<Pose>& gt);

PointMetrics evaluatePoints(const std::vector<Eigen::Vector3d>& est,
                            const std::vector<int>& ids,
                            const std::vector<Eigen::Vector3d>& gt);

LineMetrics evaluateLines(const std::vector<Eigen::Vector3d>& dirs,
                          const std::vector<Eigen::Vector3d>& closest,
                          const std::vector<int>& ids,
                          const std::vector<Line3D>& gt);

}  // namespace pwmp

#endif  // PWMP_EVALUATOR_H_
