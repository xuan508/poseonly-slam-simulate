#include <Eigen/Core>
#include <Eigen/Geometry>
#include <g2o/types/slam3d/isometry3d_mappings.h>
#include "g2o_optimization/edge_project_point.h"
#include "pwmp/compute_counter.h"

// monocular point
EdgeSE3ProjectPoint::EdgeSE3ProjectPoint()
    : g2o::BaseBinaryEdge<2, Eigen::Vector2d, g2o::VertexPointXYZ, VertexVIPose>() {}

bool EdgeSE3ProjectPoint::read(std::istream &is) {
  g2o::internal::readVector(is, _measurement);
  return readInformationMatrix(is);
}

bool EdgeSE3ProjectPoint::write(std::ostream &os) const {
  g2o::internal::writeVector(os, measurement());
  return writeInformationMatrix(os);
}
//修改
void EdgeSE3ProjectPoint::computeError() {
  pwmp::countComputeError();
  const g2o::VertexPointXYZ *v1 =
      static_cast<const g2o::VertexPointXYZ *>(_vertices[0]);
  const VertexVIPose *v2 = static_cast<const VertexVIPose *>(_vertices[1]);
//   std::cout << "位姿" << v2->estimate().Rcw << " " << v2->estimate().tcw.transpose() << std::endl;
  Eigen::Vector2d obs(_measurement);
  // std::cout << "观测值: " << obs.transpose() << std::endl;
  // std::cout << "预测值: " << cam_project(v2->estimate().Rcw * v1->estimate() + v2->estimate().tcw).transpose() << std::endl;
  _error = obs - cam_project(v2->estimate().Rcw * v1->estimate() + v2->estimate().tcw);
//   std::cout << "3d point in world frame: " << v1->estimate().transpose() << std::endl;
//   std::cout << "3d point in camera frame: " << (v2->estimate().Rcw * v1->estimate() + v2->estimate().tcw).transpose() << std::endl;
  // std::cout << "1: " << _error.transpose() << std::endl;
}
EdgeMultiFrameSE3ProjectPoint::EdgeMultiFrameSE3ProjectPoint()
    : g2o::BaseMultiEdge<2, Eigen::Vector2d>() {
        resize(3); // 3个顶点：B帧、F帧、I帧
    }

bool EdgeMultiFrameSE3ProjectPoint::read(std::istream& is) {
    double u_b, v_b, u_f, v_f, u_i, v_i;
    is >> u_b >> v_b >> u_f >> v_f >> u_i >> v_i;
    keypoint_b_ = Eigen::Vector2d(u_b, v_b);
    keypoint_f_ = Eigen::Vector2d(u_f, v_f);
    keypoint_i_ = Eigen::Vector2d(u_i, v_i);
    is >> fx >> fy >> cx >> cy;
    return is.good();
}

bool EdgeMultiFrameSE3ProjectPoint::write(std::ostream& os) const {
    os << keypoint_b_.x() << " " << keypoint_b_.y() << " "
       << keypoint_f_.x() << " " << keypoint_f_.y() << " "
       << keypoint_i_.x() << " " << keypoint_i_.y() << " ";
    os << fx << " " << fy << " " << cx << " " << cy;
    return os.good();
}

Eigen::Vector3d EdgeMultiFrameSE3ProjectPoint::pixel2NormPoint(const Eigen::Vector2d& keypoint) const {
    Eigen::Vector3d norm_point;
    //std::cout << "fx=" << fx << ", fy=" << fy << ", cx=" << cx << ", cy=" << cy << std::endl; 
    norm_point.x() = (keypoint.x() - cx) / fx;
    norm_point.y() = (keypoint.y() - cy) / fy;
    norm_point.z() = 1.0;
    return norm_point;
}
Eigen::Vector2d EdgeMultiFrameSE3ProjectPoint::Norm2Pointpixel(const Eigen::Vector3d& norm_point) const {
    Eigen::Vector2d pixel;
    pixel.x() = norm_point.x() * fx + cx;
    pixel.y() = norm_point.y() * fy + cy;
    return pixel;
}

void EdgeMultiFrameSE3ProjectPoint::computeError() {
    pwmp::countComputeError();
    /************************ 1. 提取多帧位姿顶点 ************************/
    const VertexVIPose* vB = static_cast<const VertexVIPose*>(_vertices[0]); // B帧位姿
    const VertexVIPose* vF = static_cast<const VertexVIPose*>(_vertices[1]); // F帧位姿
    const VertexVIPose* vI = static_cast<const VertexVIPose*>(_vertices[2]); // I帧位姿
    const Eigen::Matrix3d& R_b = vB->estimate().Rcw;
    const Eigen::Vector3d& t_b = vB->estimate().tcw;
    const Eigen::Matrix3d& R_f = vF->estimate().Rcw;
    const Eigen::Vector3d& t_f = vF->estimate().tcw;
    const Eigen::Matrix3d& R_i = vI->estimate().Rcw;
    const Eigen::Vector3d& t_i = vI->estimate().tcw;
    // std::cout << "B frame pose: R = \n" << R_b << "\nt = " << t_b.transpose() << std::endl;
    // std::cout << "F frame pose: R = \n" << R_f << "\nt = " << t_f.transpose() << std::endl;
    // std::cout << "I frame pose: R = \n" << R_i << "\nt = " << t_i.transpose() << std::endl;
    /************************ 2. 像素→归一化点（核心新增） ************************/
    Eigen::Vector3d X_b = pixel2NormPoint(keypoint_b_); // B帧：像素→归一化点
    Eigen::Vector3d X_f = pixel2NormPoint(keypoint_f_); // F帧：像素→归一化点
    Eigen::Vector3d X_i = pixel2NormPoint(keypoint_i_); // I帧：像素→归一化点
    // std::cout << "Keypoint in B frame (pixel): " << keypoint_b_.transpose() << std::endl;
    // std::cout << "Keypoint in F frame (pixel): " << keypoint_f_.transpose() << std::endl;
    // std::cout << "Keypoint in I frame (pixel): " << keypoint_i_.transpose() << std::endl;
    // std::cout << "Keypoint in B frame (normalized): " << X_b.transpose() << std::endl;
    // std::cout << "Keypoint in F frame (normalized): " << X_f.transpose() << std::endl;
    // std::cout << "Keypoint in I frame (normalized): " << X_i.transpose() << std::endl;
    Eigen::Vector2d obs(_measurement);

    /************************ 3. 计算帧间相对位姿 ************************/
    Eigen::Matrix3d R_bf = R_f * R_b.transpose(); // B→F 相对旋转
    Eigen::Vector3d t_bf = t_f - R_bf * t_b;      // B→F 相对平移
    Eigen::Matrix3d R_bi = R_i * R_b.transpose(); // B→I 相对旋转
    Eigen::Vector3d t_bi = t_i - R_bi * t_b;      // B→I 相对平移
    // std::cout << "Relative pose B->F: R = \n" << R_bf << "\nt = " << t_bf.transpose() << std::endl;
    // std::cout << "Relative pose B->I: R = \n" << R_bi << "\nt = " << t_bi.transpose() << std::endl;
    /************************ 4. 预测I帧归一化点 ************************/
    double lamda_bf = (t_bf.cross(X_f)).norm();   // 几何系数1
    double theta_bf = (X_f.cross(R_bf * X_b)).norm(); // 几何系数2
    Eigen::Vector3d predictedPoint = lamda_bf * R_bi * X_b + theta_bf * t_bi; // 预测点
    // std::cout << "Predicted Point before normalization: " << predictedPoint.transpose() << std::endl;
    // 归一化到z=1平面
    double depthInv = 1.0 / predictedPoint.z();
    predictedPoint.x() *= depthInv;
    predictedPoint.y() *= depthInv;
    Eigen::Vector2d predictedPointPixel = Norm2Pointpixel(predictedPoint);
    // if (_error.norm() > 1) {
    //     _error = Eigen::Vector2d::Zero(); // 大误差时残差置零，避免影响优化
    // }
    //     this->setLevel(1); // 设置level=1，g2o会跳过此edge
    // std::cout << "Predicted Point : " << predictedPointPixel.transpose() << std::endl;
    // /************************ 5. 计算残差 ************************/
    // std::cout << "Observed Point : " << obs.transpose() << std::endl;
    // std::cout << "Observed Point (normalized): " << X_i.head<2>() << std::endl;
    // std::cout << "Predicted Point (normalized): " << predictedPoint.head<2>() << std::endl;
    // std::cout << "2: " << (obs - predictedPointPixel).transpose() << std::endl;
    _error = obs - predictedPointPixel; // 2维残差
}
bool EdgeMultiFrameSE3ProjectPoint::isDepthPositive() {
    // 1. 提取多帧位姿顶点 (和 computeError 完全一致)
    const VertexVIPose* vB = static_cast<const VertexVIPose*>(_vertices[0]);
    const VertexVIPose* vF = static_cast<const VertexVIPose*>(_vertices[1]);
    const VertexVIPose* vI = static_cast<const VertexVIPose*>(_vertices[2]);

    const Eigen::Matrix3d& R_b = vB->estimate().Rcw;
    const Eigen::Vector3d& t_b = vB->estimate().tcw;
    const Eigen::Matrix3d& R_f = vF->estimate().Rcw;
    const Eigen::Vector3d& t_f = vF->estimate().tcw;
    const Eigen::Matrix3d& R_i = vI->estimate().Rcw;
    const Eigen::Vector3d& t_i = vI->estimate().tcw;

    // 2. 像素→归一化点
    Eigen::Vector3d X_b = pixel2NormPoint(keypoint_b_);
    Eigen::Vector3d X_f = pixel2NormPoint(keypoint_f_);
    Eigen::Vector3d X_i = pixel2NormPoint(keypoint_i_);

    // 3. 相对位姿
    Eigen::Matrix3d R_bf = R_f * R_b.transpose();
    Eigen::Vector3d t_bf = t_f - R_bf * t_b;
    Eigen::Matrix3d R_bi = R_i * R_b.transpose();
    Eigen::Vector3d t_bi = t_i - R_bi * t_b;

    // 4. 重新计算预测点 (和你误差函数完全一样)
    double lamda_bf = (t_bf.cross(X_f)).norm();
    double theta_bf = (X_f.cross(R_bf * X_b)).norm();
    Eigen::Vector3d predictedPoint = lamda_bf * R_bi * X_b + theta_bf * t_bi;

    // ===================== 核心判断 =====================
    // 深度必须 > 0 (相机前向点才有效)
    return predictedPoint.z() > 1e-6;
}

// Multi-frame stereo point projection edge
EdgeMultiFrameSE3ProjectStereoPoint::EdgeMultiFrameSE3ProjectStereoPoint()
    :g2o::BaseBinaryEdge<2, Eigen::Vector2d, VertexVIPose, VertexVIPose>() {}

bool EdgeMultiFrameSE3ProjectStereoPoint::read(std::istream& is) {
    double u_l, v_l, u_r, v_r;
    is >> u_l >> v_l >> u_r >> v_r;
    // keypoint_l_ = Eigen::Vector2d(u_l, v_l);
    // keypoint_r_ = Eigen::Vector2d(u_r, v_r);
    is >> fx >> fy >> cx >> cy >> bf;
    return is.good();
}

bool EdgeMultiFrameSE3ProjectStereoPoint::write(std::ostream& os) const {
    os << keypoint_l_.x() << " " << keypoint_l_.y() << " "
       << keypoint_r_.x() << " " << keypoint_r_.y() << " ";
    os << fx << " " << fy << " " << cx << " " << cy << " " << bf;
    return os.good();
}

Eigen::Vector3d EdgeMultiFrameSE3ProjectStereoPoint::pixel2NormPoint(const Eigen::Vector3d& keypoint) const {
    Eigen::Vector3d norm_point;
    norm_point.x() = (keypoint.x() - cx) / fx;
    norm_point.y() = (keypoint.y() - cy) / fy;
    norm_point.z() = 1.0;
    return norm_point;
}

Eigen::Vector3d EdgeMultiFrameSE3ProjectStereoPoint::cam_project(const Eigen::Vector3d& point) const {
    double z_inv = 1.0 / point(2);
    Eigen::Vector3d point_3d;
    std::cout << "fx=" << fx << ", fy=" << fy << ", cx=" << cx << ", cy=" << cy << ", bf=" << bf << std::endl;  
    point_3d(0) = point(0) * z_inv * fx + cx;
    point_3d(1) = point(1) * z_inv * fy + cy;
    point_3d(2) = point_3d(0) - bf * z_inv;
    return point_3d;
}

void EdgeMultiFrameSE3ProjectStereoPoint::computeError() {
}



bool EdgeSE3ProjectPoint::isDepthPositive(){
  const g2o::VertexPointXYZ *v1 =
      static_cast<const g2o::VertexPointXYZ *>(_vertices[0]);
  const VertexVIPose *v2 = static_cast<const VertexVIPose *>(_vertices[1]);
  return (v2->estimate().Rcw * v1->estimate() + v2->estimate().tcw)(2) > 0;
}

Eigen::Vector2d EdgeSE3ProjectPoint::cam_project(const Eigen::Vector3d& point) const {
  double z_inv = 1.0 / point(2);
  Eigen::Vector2d point_2d;
//   std::cout << "fx=" << fx << ", fy=" << fy << ", cx=" << cx << ", cy=" << cy << std::endl;
//   std::cout << "point:" << point.transpose()<< std::endl;
  point_2d(0) = point(0) * z_inv * fx + cx;
  point_2d(1) = point(1) * z_inv * fy + cy;
  return point_2d;
}

// Eigen::Matrix<double, 2, 3> EdgeSE3ProjectPoint::cam_projection_jacobian(const Eigen::Vector3d &point) const {
//   Eigen::Matrix<double, 2, 3> jac;
//   jac(0, 0) = fx / point[2];
//   jac(0, 1) = 0.;
//   jac(0, 2) = -fx * point[0] / (point[2] * point[2]);
//   jac(1, 0) = 0.;
//   jac(1, 1) = fy / point[2];
//   jac(1, 2) = -fy * point[1] / (point[2] * point[2]);
//   return jac;
// }

// void EdgeSE3ProjectPoint::linearizeOplus(){

//   const g2o::VertexPointXYZ *v1 =
//       static_cast<const g2o::VertexPointXYZ *>(_vertices[0]);
//   const VertexVIPose *v2 = static_cast<const VertexVIPose *>(_vertices[1]);

//   const Eigen::Matrix3d& Rcw = v2->estimate().Rcw;
//   const Eigen::Matrix3d& Rcb = v2->estimate().Rcb;
//   const Eigen::Vector3d& tcw = v2->estimate().tcw;

//   const Eigen::Vector3d Xc = Rcw * v1->estimate() + tcw;
//   const Eigen::Vector3d Xb = v2->estimate().Rbc * Xc + v2->estimate().tbc;

//   const Eigen::Matrix<double,2,3> projection_jacobian = cam_projection_jacobian(Xc);
//   _jacobianOplusXi = -projection_jacobian * Rcw;

//   Eigen::Matrix<double,3,6> SE3deriv;
//   double x = Xb(0);
//   double y = Xb(1);
//   double z = Xb(2);

//   SE3deriv <<  0.0,   z,  -y, 1.0, 0.0, 0.0,
//                 -z , 0.0,   x, 0.0, 1.0, 0.0,
//                 y ,  -x, 0.0, 0.0, 0.0, 1.0;

//   _jacobianOplusXj = projection_jacobian * Rcb * SE3deriv;
// }


// stereo point
EdgeSE3ProjectStereoPoint::EdgeSE3ProjectStereoPoint()
    : g2o::BaseBinaryEdge<3, Eigen::Vector3d, g2o::VertexPointXYZ, VertexVIPose>() {}

bool EdgeSE3ProjectStereoPoint::read(std::istream &is) {
  g2o::internal::readVector(is, _measurement);
  return readInformationMatrix(is);
}

bool EdgeSE3ProjectStereoPoint::write(std::ostream &os) const {
  g2o::internal::writeVector(os, measurement());
  return writeInformationMatrix(os);
}
//修改
void EdgeSE3ProjectStereoPoint::computeError() {
  const g2o::VertexPointXYZ *v1 =
      static_cast<const g2o::VertexPointXYZ *>(_vertices[0]);
  const VertexVIPose *v2 = static_cast<const VertexVIPose *>(_vertices[1]);
  Eigen::Vector3d obs(_measurement);
  _error = obs - cam_project(v2->estimate().Rcw * v1->estimate() + v2->estimate().tcw);
}

bool EdgeSE3ProjectStereoPoint::isDepthPositive(){
  const g2o::VertexPointXYZ *v1 =
      static_cast<const g2o::VertexPointXYZ *>(_vertices[0]);
  const VertexVIPose *v2 = static_cast<const VertexVIPose *>(_vertices[1]);
  return (v2->estimate().Rcw * v1->estimate() + v2->estimate().tcw)(2) > 0;
}

Eigen::Vector3d EdgeSE3ProjectStereoPoint::cam_project(const Eigen::Vector3d& point) const {
  double z_inv = 1.0 / point(2);
  Eigen::Vector3d point_2d;
  point_2d(0) = point(0) * z_inv * fx + cx;
  point_2d(1) = point(1) * z_inv * fy + cy;
  point_2d(2) = point_2d(0) - bf * z_inv;
  return point_2d;
}

// Eigen::Matrix<double, 2, 3> EdgeSE3ProjectStereoPoint::cam_projection_jacobian(const Eigen::Vector3d &point) const {
//   Eigen::Matrix<double, 2, 3> jac;
//   jac(0, 0) = fx / point[2];
//   jac(0, 1) = 0.;
//   jac(0, 2) = -fx * point[0] / (point[2] * point[2]);
//   jac(1, 0) = 0.;
//   jac(1, 1) = fy / point[2];
//   jac(1, 2) = -fy * point[1] / (point[2] * point[2]);
//   return jac;
// }

// void EdgeSE3ProjectStereoPoint::linearizeOplus(){

//   const g2o::VertexPointXYZ *v1 =
//       static_cast<const g2o::VertexPointXYZ *>(_vertices[0]);
//   const VertexVIPose *v2 = static_cast<const VertexVIPose *>(_vertices[1]);

//   const Eigen::Matrix3d& Rcw = v2->estimate().Rcw;
//   const Eigen::Matrix3d& Rcb = v2->estimate().Rcb;
//   const Eigen::Vector3d& tcw = v2->estimate().tcw;

//   const Eigen::Vector3d Xc = Rcw * v1->estimate() + tcw;
//   const Eigen::Vector3d Xb = v2->estimate().Rbc * Xc + v2->estimate().tbc;
//   const double inv_z2 = 1.0 / (Xc(2) * Xc(2));


//   Eigen::Matrix<double,3,3> projection_jacobian;
//   projection_jacobian.block<2,3>(0,0) = cam_projection_jacobian(Xc);
//   projection_jacobian.block<1,3>(2,0) = projection_jacobian.block<1,3>(0,0);
//   projection_jacobian(2,2) += bf * inv_z2;
//   _jacobianOplusXi = -projection_jacobian * Rcw;

//   Eigen::Matrix<double,3,6> SE3deriv;
//   double x = Xb(0);
//   double y = Xb(1);
//   double z = Xb(2);

//   SE3deriv <<  0.0,   z,  -y, 1.0, 0.0, 0.0,
//                 -z , 0.0,   x, 0.0, 1.0, 0.0,
//                 y ,  -x, 0.0, 0.0, 0.0, 1.0;

//   _jacobianOplusXj = projection_jacobian * Rcb * SE3deriv;
// }