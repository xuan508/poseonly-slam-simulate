#ifndef EDGE_PROJECT_POINT_H_
#define EDGE_PROJECT_POINT_H_

#include <Eigen/Core> 
#include <Eigen/Geometry>
#include <g2o/core/base_binary_edge.h>
#include <g2o/types/slam3d/vertex_pointxyz.h>
#include <g2o/types/sba/g2o_types_sba_api.h>
#include <g2o/types/sba/vertex_se3_expmap.h>
#include <g2o/types/slam3d_addons/line3d.h>
#include <g2o/core/base_multi_edge.h>
#include "g2o_optimization/vertex_vi_pose.h"

class EdgeSE3ProjectPoint
    : public g2o::BaseBinaryEdge<2, Eigen::Vector2d, g2o::VertexPointXYZ, VertexVIPose> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  EdgeSE3ProjectPoint();

  bool read(std::istream &is);
  bool write(std::ostream &os) const;
  void computeError();
  bool isDepthPositive();

  Eigen::Vector2d cam_project(const Eigen::Vector3d& point) const;
  // Eigen::Matrix<double, 2, 3> cam_projection_jacobian(const Eigen::Vector3d &point) const;
  // virtual void linearizeOplus();

  double fx, fy, cx, cy;
};
// 多帧投影边（仿照EdgeSE3ProjectPoint的接口设计，适用于多帧优化场景）
class EdgeMultiFrameSE3ProjectPoint
    : public g2o::BaseMultiEdge<2, Eigen::Vector2d>  // 这里改！ 
{ 
 public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    // 构造函数（无参+带归一化点参数）
    EdgeMultiFrameSE3ProjectPoint();
    // 仿照原类的基础接口（保持一致性）
    bool read(std::istream &is) ;
    bool write(std::ostream &os) const ;
    
    // 核心误差计算函数（改造后的多帧逻辑）
    void computeError() ;
    // 可选：深度校验（多帧场景下的扩展）
    bool isDepthPositive();
    // 相机内参（虽然多帧用归一化点，但保留接口兼容原代码）
    double fx, fy, cx, cy;
    Eigen::Vector2d keypoint_b_;  // B帧像素坐标
    Eigen::Vector2d keypoint_f_;  // F帧像素坐标
    Eigen::Vector2d keypoint_i_;  // I帧像素坐标

    // 工具函数：内部像素转归一化点（无需暴露到外部）
    Eigen::Vector3d pixel2NormPoint(const Eigen::Vector2d& keypoint) const ;
    Eigen::Vector2d Norm2Pointpixel(const Eigen::Vector3d& norm_point) const;
 
};

// 多帧 Stereo 投影边（与 Mono 多帧投影边对称）
class EdgeMultiFrameSE3ProjectStereoPoint
    : public g2o::BaseBinaryEdge<2, Eigen::Vector2d, VertexVIPose, VertexVIPose> {
 public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    EdgeMultiFrameSE3ProjectStereoPoint();

    bool read(std::istream &is);
    bool write(std::ostream &os) const;
    void computeError();
    bool isDepthPositive();

    double fx, fy, cx, cy, bf;
    Eigen::Vector3d keypoint_r_;  // B帧像素坐标 (uL, vL, uR)
    Eigen::Vector3d keypoint_l_;  // F帧像素坐标 (uL, vL, uR)

    Eigen::Vector3d pixel2NormPoint(const Eigen::Vector3d& keypoint) const;
    Eigen::Vector3d cam_project(const Eigen::Vector3d& point) const;
};

class EdgeSE3ProjectStereoPoint
    : public g2o::BaseBinaryEdge<3, Eigen::Vector3d, g2o::VertexPointXYZ, VertexVIPose> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  EdgeSE3ProjectStereoPoint();

  bool read(std::istream &is);
  bool write(std::ostream &os) const;
  void computeError();
  bool isDepthPositive();

  Eigen::Vector3d cam_project(const Eigen::Vector3d& point) const;
  // Eigen::Matrix<double, 2, 3> cam_projection_jacobian(const Eigen::Vector3d &point) const;
  // virtual void linearizeOplus();
  
  double fx, fy, cx, cy, bf;
};

#endif  // EDGE_PROJECT_POINT_H_
