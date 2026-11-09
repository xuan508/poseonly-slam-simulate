#ifndef PWMP_TRIANGULATION_H_
#define PWMP_TRIANGULATION_H_

#include <vector>

#include <Eigen/Core>

#include "pwmp/types.h"

namespace pwmp {

// All-frame unweighted linear least-squares point triangulation:
//   min_p sum_i || d_i x (p - c_i) ||^2
bool triangulatePoint(const std::vector<int>& frames,
                      const std::vector<Eigen::Vector2d>& uvs,
                      const std::vector<Pose>& poses,
                      const CameraIntrinsics& K,
                      Eigen::Vector3d* P);

// All-frame unweighted two-step line triangulation. Returns unit direction d
// and the closest point q to the origin (q . d = 0).
bool triangulateLine(const std::vector<int>& frames,
                     const std::vector<Eigen::Vector3d>& lines,
                     const std::vector<Pose>& poses,
                     const CameraIntrinsics& K,
                     Eigen::Vector3d* d,
                     Eigen::Vector3d* q);

}  // namespace pwmp

#endif  // PWMP_TRIANGULATION_H_
