#ifndef PWMP_TRIANGULATION_H_
#define PWMP_TRIANGULATION_H_

#include <vector>

#include <Eigen/Core>

#include "pwmp/types.h"

namespace pwmp {

// 全帧不加权线性最小二乘点三角化：
//   min_p sum_i || d_i × (p - c_i) ||^2
bool triangulatePoint(const std::vector<int>& frames,
                      const std::vector<Eigen::Vector2d>& uvs,
                      const std::vector<Pose>& poses,
                      const CameraIntrinsics& K,
                      Eigen::Vector3d* P);

// 全帧不加权两步法线三角化。返回单位方向 d 和离原点最近的点 q
// （满足 q · d = 0）。
bool triangulateLine(const std::vector<int>& frames,
                     const std::vector<Eigen::Vector3d>& lines,
                     const std::vector<Pose>& poses,
                     const CameraIntrinsics& K,
                     Eigen::Vector3d* d,
                     Eigen::Vector3d* q);

}  // namespace pwmp

#endif  // PWMP_TRIANGULATION_H_
