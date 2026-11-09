#ifndef PWMP_TYPES_H_
#define PWMP_TYPES_H_

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace pwmp {

struct CameraIntrinsics {
  double fx = 500.0;
  double fy = 500.0;
  double cx = 320.0;
  double cy = 240.0;
  int width = 640;
  int height = 480;
};

// Camera pose convention: x_cam = R_cw * x_world + t_cw.
struct Pose {
  Eigen::Matrix3d R_cw = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_cw = Eigen::Vector3d::Zero();

  Eigen::Matrix3d R_wc() const { return R_cw.transpose(); }
  Eigen::Vector3d cameraCenter() const { return -R_cw.transpose() * t_cw; }
};

struct Line3D {
  Eigen::Vector3d p0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d p1 = Eigen::Vector3d::Zero();

  Eigen::Vector3d midpoint() const { return 0.5 * (p0 + p1); }
  Eigen::Vector3d direction() const { return (p1 - p0).normalized(); }
  double length() const { return (p1 - p0).norm(); }
};

struct PointObservation {
  int frame_id = -1;
  int point_id = -1;
  Eigen::Vector2d uv = Eigen::Vector2d::Zero();
};

struct LineObservation {
  int frame_id = -1;
  int line_id = -1;
  // Normalized image line (a, b, c), a^2 + b^2 = 1, l^T [u, v, 1] = 0.
  Eigen::Vector3d l = Eigen::Vector3d::Zero();
  // Noisy image endpoints used to form l. Needed for image-space line residuals.
  Eigen::Vector2d uv0 = Eigen::Vector2d::Zero();
  Eigen::Vector2d uv1 = Eigen::Vector2d::Zero();
};

}  // namespace pwmp

#endif  // PWMP_TYPES_H_
