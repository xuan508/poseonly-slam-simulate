#ifndef PWMP_DATASET_H_
#define PWMP_DATASET_H_

#include <string>
#include <vector>

#include "pwmp/types.h"

namespace pwmp {

struct Dataset {
  CameraIntrinsics K;
  std::vector<Pose> poses_gt;
  std::vector<Pose> poses_init;
  std::vector<Eigen::Vector3d> points_gt;
  std::vector<Line3D> lines_gt;
  std::vector<PointObservation> point_obs;
  std::vector<LineObservation> line_obs;
};

// Loads camera_intrinsics.txt, poses_gt.txt, poses_init.txt, points_gt.txt,
// lines_gt.txt, point_observations.txt, line_observations.txt from dir.
bool loadDataset(const std::string& dir, Dataset* data);

}  // namespace pwmp

#endif  // PWMP_DATASET_H_
