#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "pwmp/data_generator.h"

namespace {

int g_failures = 0;

void check(bool ok, const std::string& message) {
  if (ok) {
    std::cout << "[ OK ] " << message << "\n";
  } else {
    std::cerr << "[FAIL] " << message << "\n";
    ++g_failures;
  }
}

Eigen::Vector2d project(const pwmp::Pose& pose,
                        const pwmp::CameraIntrinsics& K,
                        const Eigen::Vector3d& P) {
  const Eigen::Vector3d Pc = pose.R_cw * P + pose.t_cw;
  return Eigen::Vector2d(K.fx * Pc.x() / Pc.z() + K.cx,
                         K.fy * Pc.y() / Pc.z() + K.cy);
}

double maxPoseDifference(const std::vector<pwmp::Pose>& a,
                         const std::vector<pwmp::Pose>& b) {
  double max_diff = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    max_diff = std::max(max_diff, (a[i].R_cw - b[i].R_cw).cwiseAbs().maxCoeff());
    max_diff = std::max(max_diff, (a[i].t_cw - b[i].t_cw).cwiseAbs().maxCoeff());
  }
  return max_diff;
}

}  // namespace

int main() {
  pwmp::GeneratorParams params;
  params.seed = 7;
  params.num_frames = 50;
  params.num_points = 120;
  params.num_lines = 30;
  params.pixel_noise = 0.0;
  params.rot_noise_deg = 0.0;
  params.trans_noise = 0.0;

  pwmp::DataGenerator generator(params);
  generator.generate();

  const auto& poses_gt = generator.posesGroundTruth();
  const auto& poses_init = generator.posesInitial();
  const auto& points = generator.pointsGroundTruth();
  const auto& lines = generator.linesGroundTruth();
  const auto& point_obs = generator.pointObservations();
  const auto& line_obs = generator.lineObservations();

  check(poses_gt.size() == static_cast<size_t>(params.num_frames),
        "frame count matches request");
  check(points.size() == static_cast<size_t>(params.num_points),
        "point count matches request");
  check(lines.size() == static_cast<size_t>(params.num_lines),
        "line count matches request");
  check(generator.stats().points_complete, "point scene generated completely");
  check(generator.stats().lines_complete, "line scene generated completely");

  check(maxPoseDifference(poses_gt, poses_init) < 1e-15,
        "zero pose noise makes initial poses equal ground truth");

  double max_point_error = 0.0;
  for (const auto& obs : point_obs) {
    const Eigen::Vector2d uv =
        project(poses_gt[obs.frame_id], params.K, points[obs.point_id]);
    max_point_error = std::max(max_point_error, (uv - obs.uv).norm());
  }
  check(max_point_error < 1e-9,
        "clean point observations reproject exactly (max err " +
            std::to_string(max_point_error) + " px)");

  double max_line_error = 0.0;
  double max_line_norm_error = 0.0;
  double max_line_endpoint_error = 0.0;
  double max_line_consistency_error = 0.0;
  for (const auto& obs : line_obs) {
    const pwmp::Line3D& line = lines[obs.line_id];
    const Eigen::Vector2d uv0 =
        project(poses_gt[obs.frame_id], params.K, line.p0);
    const Eigen::Vector2d uv1 =
        project(poses_gt[obs.frame_id], params.K, line.p1);
    Eigen::Vector3d expected =
        Eigen::Vector3d(uv0.x(), uv0.y(), 1.0)
            .cross(Eigen::Vector3d(uv1.x(), uv1.y(), 1.0));
    const double norm = std::hypot(expected.x(), expected.y());
    if (norm < 1e-12) {
      max_line_error = 1e9;
      continue;
    }
    expected /= norm;
    // Image lines are normalized by a^2 + b^2 = 1, not by their full 3D norm.
    max_line_error =
        std::max(max_line_error, (expected - obs.l).cwiseAbs().maxCoeff());
    max_line_norm_error =
        std::max(max_line_norm_error,
                 std::abs(std::hypot(obs.l.x(), obs.l.y()) - 1.0));
    max_line_endpoint_error =
        std::max({max_line_endpoint_error, (uv0 - obs.uv0).norm(),
                  (uv1 - obs.uv1).norm()});

    Eigen::Vector3d from_endpoints =
        Eigen::Vector3d(obs.uv0.x(), obs.uv0.y(), 1.0)
            .cross(Eigen::Vector3d(obs.uv1.x(), obs.uv1.y(), 1.0));
    const double n2 = std::hypot(from_endpoints.x(), from_endpoints.y());
    if (n2 > 1e-12) {
      from_endpoints /= n2;
      max_line_consistency_error =
          std::max(max_line_consistency_error,
                   (from_endpoints - obs.l).cwiseAbs().maxCoeff());
    }
  }
  check(max_line_error < 1e-9,
        "clean line observations match projected endpoints (max err " +
            std::to_string(max_line_error) + ")");
  check(max_line_norm_error < 1e-12,
        "image line coefficients satisfy a^2 + b^2 = 1");
  check(max_line_endpoint_error < 1e-9,
        "stored noisy endpoints equal clean projections (max err " +
            std::to_string(max_line_endpoint_error) + ")");
  check(max_line_consistency_error < 1e-12,
        "stored line equals normalized cross product of stored endpoints");

  check(!point_obs.empty(), "point observations exist");
  check(!line_obs.empty(), "line observations exist");
  check(generator.stats().points_with_obs ==
            static_cast<int>(points.size()),
        "every point is visible in at least one frame");
  check(generator.stats().usable_points > 0,
        "some points have enough observations");
  check(generator.stats().lines_with_obs > 0,
        "some lines are visible in at least one frame");
  check(generator.stats().usable_lines > 0,
        "some lines have enough observations");
  check(generator.stats().min_point_obs < params.num_frames,
        "point visibility varies across frames (min obs " +
            std::to_string(generator.stats().min_point_obs) + " < " +
            std::to_string(params.num_frames) + ")");
  check(generator.stats().max_point_obs <= params.num_frames,
        "point observation count does not exceed frame count");
  check(generator.stats().max_line_obs <= params.num_frames,
        "line observation count does not exceed frame count");

  // The 3D scene must not depend on how many frames sample the trajectory.
  pwmp::GeneratorParams fewer = params;
  fewer.num_frames = 10;
  pwmp::DataGenerator fewer_gen(fewer);
  fewer_gen.generate();
  bool same_scene =
      fewer_gen.pointsGroundTruth().size() == points.size() &&
      fewer_gen.linesGroundTruth().size() == lines.size();
  if (same_scene) {
    for (size_t i = 0; i < points.size(); ++i) {
      same_scene =
          same_scene && (fewer_gen.pointsGroundTruth()[i] - points[i]).norm() == 0.0;
    }
    for (size_t i = 0; i < lines.size(); ++i) {
      same_scene =
          same_scene &&
          (fewer_gen.linesGroundTruth()[i].p0 - lines[i].p0).norm() == 0.0 &&
          (fewer_gen.linesGroundTruth()[i].p1 - lines[i].p1).norm() == 0.0;
    }
  }
  check(same_scene, "scene does not depend on frame count");

  // Same seed must produce bit-identical data.
  pwmp::DataGenerator repeat(params);
  repeat.generate();
  bool deterministic = repeat.pointsGroundTruth().size() == points.size() &&
                       repeat.linesGroundTruth().size() == lines.size() &&
                       repeat.pointObservations().size() == point_obs.size() &&
                       repeat.lineObservations().size() == line_obs.size();
  if (deterministic) {
    for (size_t i = 0; i < points.size(); ++i) {
      deterministic = deterministic &&
                      (repeat.pointsGroundTruth()[i] - points[i]).norm() == 0.0;
    }
    for (size_t i = 0; i < point_obs.size(); ++i) {
      deterministic =
          deterministic &&
          (repeat.pointObservations()[i].uv - point_obs[i].uv).norm() == 0.0;
    }
    deterministic = deterministic &&
                    maxPoseDifference(repeat.posesInitial(), poses_init) == 0.0;
  }
  check(deterministic, "same seed produces identical data");

  // A different seed must change the data.
  pwmp::GeneratorParams other = params;
  other.seed = params.seed + 1;
  pwmp::DataGenerator different(other);
  different.generate();
  const bool seed_changes_data =
      !different.pointsGroundTruth().empty() &&
      (different.pointsGroundTruth()[0] - points[0]).norm() > 1e-9;
  check(seed_changes_data, "different seed changes generated points");

  // Noisy mode: observations and initial poses must actually be perturbed.
  pwmp::GeneratorParams noisy = params;
  noisy.pixel_noise = 1.0;
  noisy.rot_noise_deg = 1.0;
  noisy.trans_noise = 0.05;
  pwmp::DataGenerator noisy_gen(noisy);
  noisy_gen.generate();
  check(noisy_gen.pointObservations().size() == point_obs.size(),
        "pixel noise does not change feature visibility");

  double mean_pixel_shift = 0.0;
  for (size_t i = 0; i < point_obs.size(); ++i) {
    mean_pixel_shift +=
        (noisy_gen.pointObservations()[i].uv - point_obs[i].uv).norm();
  }
  mean_pixel_shift /= std::max<size_t>(1, point_obs.size());
  check(mean_pixel_shift > 0.1 && mean_pixel_shift < 10.0,
        "pixel noise magnitude is reasonable (mean " +
            std::to_string(mean_pixel_shift) + " px)");

  double bias_u = 0.0;
  double bias_v = 0.0;
  for (size_t i = 0; i < point_obs.size(); ++i) {
    const Eigen::Vector2d d =
        noisy_gen.pointObservations()[i].uv - point_obs[i].uv;
    bias_u += d.x();
    bias_v += d.y();
  }
  bias_u /= std::max<size_t>(1, point_obs.size());
  bias_v /= std::max<size_t>(1, point_obs.size());
  check(std::abs(bias_u) < 0.3 && std::abs(bias_v) < 0.3,
        "pixel noise has near-zero mean (bias " + std::to_string(bias_u) +
            ", " + std::to_string(bias_v) + " px)");

  check(maxPoseDifference(noisy_gen.posesInitial(), poses_init) > 1e-6,
        "pose noise perturbs initial poses");

  double mean_rot_error_deg = 0.0;
  double mean_trans_error = 0.0;
  for (size_t i = 0; i < poses_gt.size(); ++i) {
    const Eigen::Matrix3d dR =
        noisy_gen.posesInitial()[i].R_cw * poses_gt[i].R_cw.transpose();
    const double cos_angle =
        std::min(1.0, std::max(-1.0, (dR.trace() - 1.0) / 2.0));
    mean_rot_error_deg += std::acos(cos_angle) * 180.0 / std::acos(-1.0);
    mean_trans_error += (noisy_gen.posesInitial()[i].cameraCenter() -
                         poses_gt[i].cameraCenter())
                            .norm();
  }
  mean_rot_error_deg /= std::max<size_t>(1, poses_gt.size());
  mean_trans_error /= std::max<size_t>(1, poses_gt.size());
  check(mean_rot_error_deg > 0.1 && mean_rot_error_deg < 3.0,
        "rotation noise magnitude is reasonable (mean " +
            std::to_string(mean_rot_error_deg) + " deg)");
  check(mean_trans_error > 0.01 && mean_trans_error < 0.2,
        "translation noise magnitude is reasonable (mean " +
            std::to_string(mean_trans_error) + " m)");

  std::cout << "\n"
            << (g_failures == 0 ? "全部测试通过" : "存在失败用例") << "\n";
  return g_failures == 0 ? 0 : 1;
}
