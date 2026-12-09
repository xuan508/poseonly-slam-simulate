#ifndef PWMP_INNER_SOLVERS_H_
#define PWMP_INNER_SOLVERS_H_

#include <vector>

#include <Eigen/Core>

#include "pwmp/types.h"

namespace pwmp {

// 纯位姿特征消元，手写求解器与 g2o 纯位姿边共用。`frames` 是 `poses` 的
// 下标；`uvs` / `lines` 与 `frames` 顺序一一对应。

bool triangulatePointUnweighted(const std::vector<Pose>& poses,
                                const std::vector<int>& frames,
                                const std::vector<Eigen::Vector2d>& uvs,
                                const CameraIntrinsics& K, Eigen::Vector3d* P);

// PWMP 两两闭式三角化 + CRLB 信息矩阵加权融合。
bool triangulatePointPwmp(const std::vector<Pose>& poses,
                          const std::vector<int>& frames,
                          const std::vector<Eigen::Vector2d>& uvs,
                          const CameraIntrinsics& K, Eigen::Vector3d* P);

bool triangulateLineUnweighted(const std::vector<Pose>& poses,
                               const std::vector<int>& frames,
                               const std::vector<Eigen::Vector3d>& lines,
                               const CameraIntrinsics& K, Eigen::Vector3d* d,
                               Eigen::Vector3d* q);

// 两两平面求交 + 条件数/深度加权融合。
bool triangulateLinePairwiseWeighted(const std::vector<Pose>& poses,
                                     const std::vector<int>& frames,
                                     const std::vector<Eigen::Vector3d>& lines,
                                     const CameraIntrinsics& K,
                                     Eigen::Vector3d* d, Eigen::Vector3d* q);

// 像素观测对应的世界射线，以及图像直线对应的世界平面法向。
Eigen::Vector3d observationRay(const Pose& pose, const Eigen::Vector2d& uv,
                               const CameraIntrinsics& K);
Eigen::Vector3d linePlaneNormal(const Pose& pose, const Eigen::Vector3d& l,
                                const CameraIntrinsics& K);

// 两个观测端点到预测直线的有符号像素距离。
Eigen::Vector2d linePixelResidual(const Pose& pose, const Eigen::Vector2d& uv0,
                                  const Eigen::Vector2d& uv1,
                                  const Eigen::Vector3d& d,
                                  const Eigen::Vector3d& q,
                                  const CameraIntrinsics& K);

}  // namespace pwmp

#endif  // PWMP_INNER_SOLVERS_H_
