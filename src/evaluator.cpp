#include "pwmp/evaluator.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include <Eigen/Dense>

namespace pwmp {
namespace {

Eigen::Vector3d cameraCenter(const Pose& pose) {
  return -pose.R_cw.transpose() * pose.t_cw;
}

double rotationErrorDeg(const Eigen::Matrix3d& R_est,
                        const Eigen::Matrix3d& R_gt) {
  const Eigen::Matrix3d dR = R_est * R_gt.transpose();
  const double c = std::min(1.0, std::max(-1.0, (dR.trace() - 1.0) / 2.0));
  return std::acos(c) * 180.0 / std::acos(-1.0);
}

// Umeyama 对齐：dst ~= s * R * src + t。除非 estimate_scale，否则 s = 1。
bool alignUmeyama(const std::vector<Eigen::Vector3d>& src,
                  const std::vector<Eigen::Vector3d>& dst,
                  Eigen::Matrix3d* R, Eigen::Vector3d* t,
                  bool estimate_scale = false, double* scale = nullptr) {
  if (src.size() != dst.size() || src.size() < 3) return false;

  const Eigen::Vector3d mean_src =
      std::accumulate(src.begin(), src.end(), Eigen::Vector3d::Zero().eval()) /
      static_cast<double>(src.size());
  const Eigen::Vector3d mean_dst =
      std::accumulate(dst.begin(), dst.end(), Eigen::Vector3d::Zero().eval()) /
      static_cast<double>(dst.size());

  Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
  for (size_t i = 0; i < src.size(); ++i) {
    H += (dst[i] - mean_dst) * (src[i] - mean_src).transpose();
  }

  Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU |
                                               Eigen::ComputeFullV);
  const Eigen::Matrix3d U = svd.matrixU();
  const Eigen::Matrix3d V = svd.matrixV();
  Eigen::Matrix3d S = Eigen::Matrix3d::Identity();
  if ((U * V.transpose()).determinant() < 0.0) S(2, 2) = -1.0;
  *R = U * S * V.transpose();

  double s = 1.0;
  if (estimate_scale) {
    double denom = 0.0;
    for (size_t i = 0; i < src.size(); ++i) {
      denom += (src[i] - mean_src).squaredNorm();
    }
    if (denom > 1e-12) {
      s = (svd.singularValues().array() * S.diagonal().array()).sum() / denom;
      if (!std::isfinite(s) || s <= 0.0) s = 1.0;
    }
  }
  if (scale != nullptr) *scale = s;
  *t = mean_dst - s * (*R) * mean_src;
  return true;
}

double rmse(const std::vector<double>& values) {
  if (values.empty()) return 0.0;
  double sum = 0.0;
  for (double v : values) sum += v * v;
  return std::sqrt(sum / static_cast<double>(values.size()));
}

}  // namespace

PoseMetrics evaluatePoses(const std::vector<Pose>& est,
                          const std::vector<Pose>& gt) {
  PoseMetrics metrics;
  if (est.size() != gt.size() || est.empty()) return metrics;

  std::vector<Eigen::Vector3d> centers_est;
  std::vector<Eigen::Vector3d> centers_gt;
  centers_est.reserve(est.size());
  centers_gt.reserve(gt.size());
  std::vector<double> rot_errors;
  rot_errors.reserve(est.size());
  for (size_t i = 0; i < est.size(); ++i) {
    centers_est.push_back(cameraCenter(est[i]));
    centers_gt.push_back(cameraCenter(gt[i]));
    rot_errors.push_back(rotationErrorDeg(est[i].R_cw, gt[i].R_cw));
  }

  std::vector<double> unaligned;
  unaligned.reserve(est.size());
  for (size_t i = 0; i < est.size(); ++i) {
    unaligned.push_back((centers_est[i] - centers_gt[i]).norm());
  }
  metrics.ape_unaligned_rmse = rmse(unaligned);

  Eigen::Matrix3d R_align = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_align = Eigen::Vector3d::Zero();
  if (alignUmeyama(centers_est, centers_gt, &R_align, &t_align)) {
    std::vector<double> aligned;
    aligned.reserve(est.size());
    for (size_t i = 0; i < est.size(); ++i) {
      aligned.push_back((R_align * centers_est[i] + t_align - centers_gt[i]).norm());
    }
    metrics.ape_aligned_rmse = rmse(aligned);
  } else {
    metrics.ape_aligned_rmse = metrics.ape_unaligned_rmse;
  }

  // 相似变换对齐：去除全局尺度，使剩余误差反映轨迹形状。沿轨/横向拆分
  // 使用 GT 的首尾方向。
  Eigen::Matrix3d R_sim = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_sim = Eigen::Vector3d::Zero();
  double s_sim = 1.0;
  if (alignUmeyama(centers_est, centers_gt, &R_sim, &t_sim, true, &s_sim)) {
    const Eigen::Vector3d axis =
        (centers_gt.back() - centers_gt.front()).normalized();
    std::vector<double> sim_errors;
    std::vector<double> along;
    std::vector<double> cross;
    sim_errors.reserve(est.size());
    along.reserve(est.size());
    cross.reserve(est.size());
    for (size_t i = 0; i < est.size(); ++i) {
      const Eigen::Vector3d delta =
          s_sim * (R_sim * centers_est[i]) + t_sim - centers_gt[i];
      sim_errors.push_back(delta.norm());
      const double a = delta.dot(axis);
      along.push_back(a);
      cross.push_back((delta - a * axis).norm());
    }
    metrics.ape_sim_aligned_rmse = rmse(sim_errors);
    metrics.along_track_rmse = rmse(along);
    metrics.cross_track_rmse = rmse(cross);
  } else {
    metrics.ape_sim_aligned_rmse = metrics.ape_aligned_rmse;
    metrics.along_track_rmse = metrics.ape_aligned_rmse;
  }

  metrics.rot_mean_deg =
      std::accumulate(rot_errors.begin(), rot_errors.end(), 0.0) /
      static_cast<double>(rot_errors.size());
  metrics.rot_max_deg = *std::max_element(rot_errors.begin(), rot_errors.end());
  metrics.ok = true;
  return metrics;
}

PointMetrics evaluatePoints(const std::vector<Eigen::Vector3d>& est,
                            const std::vector<int>& ids,
                            const std::vector<Eigen::Vector3d>& gt) {
  PointMetrics metrics;
  if (est.size() != ids.size()) return metrics;
  std::vector<double> errors;
  std::vector<Eigen::Vector3d> est_valid;
  std::vector<Eigen::Vector3d> gt_valid;
  errors.reserve(est.size());
  est_valid.reserve(est.size());
  gt_valid.reserve(est.size());
  for (size_t i = 0; i < est.size(); ++i) {
    const int id = ids[i];
    if (id < 0 || id >= static_cast<int>(gt.size())) continue;
    errors.push_back((est[i] - gt[id]).norm());
    est_valid.push_back(est[i]);
    gt_valid.push_back(gt[id]);
  }
  if (errors.empty()) return metrics;
  metrics.count = static_cast<int>(errors.size());
  metrics.mean = std::accumulate(errors.begin(), errors.end(), 0.0) /
                 static_cast<double>(errors.size());
  metrics.rmse = rmse(errors);
  metrics.max = *std::max_element(errors.begin(), errors.end());

  metrics.rmse_aligned = metrics.rmse;
  Eigen::Matrix3d R_align;
  Eigen::Vector3d t_align;
  if (alignUmeyama(est_valid, gt_valid, &R_align, &t_align)) {
    std::vector<double> aligned;
    aligned.reserve(est_valid.size());
    for (size_t i = 0; i < est_valid.size(); ++i) {
      aligned.push_back((R_align * est_valid[i] + t_align - gt_valid[i]).norm());
    }
    metrics.rmse_aligned = rmse(aligned);
  }
  return metrics;
}

LineMetrics evaluateLines(const std::vector<Eigen::Vector3d>& dirs,
                          const std::vector<Eigen::Vector3d>& closest,
                          const std::vector<int>& ids,
                          const std::vector<Line3D>& gt) {
  LineMetrics metrics;
  if (dirs.size() != ids.size() || closest.size() != ids.size()) {
    return metrics;
  }
  std::vector<double> dir_errors;
  std::vector<double> dist_errors;
  dir_errors.reserve(dirs.size());
  dist_errors.reserve(dirs.size());
  for (size_t i = 0; i < dirs.size(); ++i) {
    const int id = ids[i];
    if (id < 0 || id >= static_cast<int>(gt.size())) continue;
    const Eigen::Vector3d d_gt = (gt[id].p1 - gt[id].p0).normalized();
    const Eigen::Vector3d m_gt = gt[id].p0.cross(d_gt);
    const Eigen::Vector3d q_gt = d_gt.cross(m_gt);
    const Eigen::Vector3d d_est = dirs[i].normalized();
    const double dot = std::min(1.0, std::max(-1.0, std::abs(d_est.dot(d_gt))));
    dir_errors.push_back(std::acos(dot));
    const Eigen::Vector3d delta = q_gt - closest[i];
    dist_errors.push_back((delta - delta.dot(d_est) * d_est).norm());
  }
  if (dir_errors.empty()) return metrics;
  metrics.count = static_cast<int>(dir_errors.size());
  metrics.dir_mean_rad =
      std::accumulate(dir_errors.begin(), dir_errors.end(), 0.0) /
      static_cast<double>(dir_errors.size());
  metrics.dir_max_rad =
      *std::max_element(dir_errors.begin(), dir_errors.end());
  metrics.dist_mean_m =
      std::accumulate(dist_errors.begin(), dist_errors.end(), 0.0) /
      static_cast<double>(dist_errors.size());
  metrics.dist_max_m =
      *std::max_element(dist_errors.begin(), dist_errors.end());
  return metrics;
}

}  // namespace pwmp
