#ifndef G2O_COMPAT_H_
#define G2O_COMPAT_H_

// 旧版 g2o（AirSLAM 使用的 tag-20230223_git）在全局作用域提供 SO3Exp /
// NormalizeRotation，新版 g2o 已移除。这里补一份等价实现，使 vendor/ 下的
// 代码不依赖具体 g2o 版本。
#include <Eigen/Core>
#include <Eigen/Geometry>

static inline void SO3Exp(const Eigen::Vector3d& w, Eigen::Matrix3d& R) {
  double theta = w.norm();
  if (theta < 1e-10) {
    R = Eigen::Matrix3d::Identity();
    return;
  }
  R = Eigen::AngleAxisd(theta, w / theta).toRotationMatrix();
}

static inline Eigen::Matrix3d NormalizeRotation(const Eigen::Matrix3d& R) {
  Eigen::Quaterniond q(R);
  q.normalize();
  return q.toRotationMatrix();
}

#endif  // G2O_COMPAT_H_
