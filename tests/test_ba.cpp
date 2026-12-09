#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "pwmp/ba.h"
#include "pwmp/data_generator.h"
#include "pwmp/evaluator.h"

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

pwmp::Dataset makeDataset(const pwmp::DataGenerator& generator) {
  pwmp::Dataset data;
  data.K = generator.params().K;
  data.poses_gt = generator.posesGroundTruth();
  data.poses_init = generator.posesInitial();
  data.points_gt = generator.pointsGroundTruth();
  data.lines_gt = generator.linesGroundTruth();
  data.point_obs = generator.pointObservations();
  data.line_obs = generator.lineObservations();
  return data;
}

bool allFinite(const std::vector<pwmp::Pose>& poses) {
  for (const auto& p : poses) {
    if (!p.R_cw.allFinite() || !p.t_cw.allFinite()) return false;
  }
  return true;
}

bool samePose(const pwmp::Pose& a, const pwmp::Pose& b) {
  return (a.R_cw - b.R_cw).cwiseAbs().maxCoeff() < 1e-12 &&
         (a.t_cw - b.t_cw).cwiseAbs().maxCoeff() < 1e-12;
}

std::vector<pwmp::Pose> freePoses(const std::vector<pwmp::Pose>& poses) {
  if (poses.size() <= 2) return {};
  return std::vector<pwmp::Pose>(poses.begin() + 1, poses.end() - 1);
}

pwmp::GeneratorParams cleanParams() {
  pwmp::GeneratorParams params;
  params.seed = 123;
  params.num_frames = 8;
  params.num_points = 60;
  params.num_lines = 20;
  params.pixel_noise = 0.0;
  params.rot_noise_deg = 0.0;
  params.trans_noise = 0.0;
  return params;
}

void testCleanBA() {
  pwmp::DataGenerator generator(cleanParams());
  generator.generate();
  const pwmp::Dataset data = makeDataset(generator);

  pwmp::BAOptions options;
  options.max_iterations = 50;
  options.use_huber = false;

  const pwmp::BAResult point_ba = pwmp::runPointBA(data, options);
  check(point_ba.ok, "clean point BA runs");
  check(point_ba.ok && point_ba.num_edges > 0, "clean point BA has edges");
  if (point_ba.ok) {
    const pwmp::PoseMetrics pm =
        pwmp::evaluatePoses(point_ba.poses, data.poses_gt);
    const pwmp::PointMetrics ptm =
        pwmp::evaluatePoints(point_ba.points, point_ba.point_ids,
                             data.points_gt);
    check(pm.ape_aligned_rmse < 1e-6,
          "clean point BA aligned APE < 1e-6 (" +
              std::to_string(pm.ape_aligned_rmse) + ")");
    check(ptm.rmse < 1e-6,
          "clean point BA point RMSE < 1e-6 (" +
              std::to_string(ptm.rmse) + ")");
    check(point_ba.final_chi2 < 1e-9,
          "clean point BA chi2 < 1e-9 (" +
              std::to_string(point_ba.final_chi2) + ")");
    check(allFinite(point_ba.poses), "clean point BA poses are finite");
    check(samePose(point_ba.poses.front(), data.poses_init.front()),
          "clean point BA keeps the gauge frame fixed");
    const double point_baseline0 =
        (data.poses_init.back().cameraCenter() -
         data.poses_init.front().cameraCenter())
            .norm();
    const double point_baseline =
        (point_ba.poses.back().cameraCenter() -
         point_ba.poses.front().cameraCenter())
            .norm();
    check(std::abs(point_baseline - point_baseline0) < 1e-6,
          "clean point BA preserves the gauge baseline");
  }

  const pwmp::BAResult line_ba = pwmp::runLineBA(data, options);
  check(line_ba.ok, "clean line BA runs");
  check(line_ba.ok && line_ba.num_edges > 0, "clean line BA has edges");
  if (line_ba.ok) {
    const pwmp::PoseMetrics pm =
        pwmp::evaluatePoses(line_ba.poses, data.poses_gt);
    const pwmp::LineMetrics lm = pwmp::evaluateLines(
        line_ba.line_dirs, line_ba.line_closest, line_ba.line_ids,
        data.lines_gt);
    check(pm.ape_aligned_rmse < 1e-6,
          "clean line BA aligned APE < 1e-6 (" +
              std::to_string(pm.ape_aligned_rmse) + ")");
    check(lm.dir_max_rad < 1e-6 && lm.dist_max_m < 1e-6,
          "clean line BA reconstruction error < 1e-6");
    check(line_ba.final_chi2 < 1e-9,
          "clean line BA chi2 < 1e-9 (" +
              std::to_string(line_ba.final_chi2) + ")");
    check(allFinite(line_ba.poses), "clean line BA poses are finite");

    double max_norm_error = 0.0;
    double max_orthogonality = 0.0;
    for (size_t i = 0; i < line_ba.line_dirs.size(); ++i) {
      max_norm_error =
          std::max(max_norm_error,
                   std::abs(line_ba.line_dirs[i].norm() - 1.0));
      max_orthogonality =
          std::max(max_orthogonality,
                   std::abs(line_ba.line_dirs[i].dot(
                       line_ba.line_closest[i])));
    }
    check(max_norm_error < 1e-9,
          "line direction stays unit length (" +
              std::to_string(max_norm_error) + ")");
    check(max_orthogonality < 1e-9,
          "line closest point stays perpendicular to direction (" +
              std::to_string(max_orthogonality) + ")");
    check(samePose(line_ba.poses.front(), data.poses_init.front()),
          "clean line BA keeps the gauge frame fixed");
    const double line_baseline0 =
        (data.poses_init.back().cameraCenter() -
         data.poses_init.front().cameraCenter())
            .norm();
    const double line_baseline =
        (line_ba.poses.back().cameraCenter() -
         line_ba.poses.front().cameraCenter())
            .norm();
    check(std::abs(line_baseline - line_baseline0) < 1e-6,
          "clean line BA preserves the gauge baseline");
  }
}

void testJointBA() {
  {
    pwmp::DataGenerator generator(cleanParams());
    generator.generate();
    const pwmp::Dataset data = makeDataset(generator);

    pwmp::BAOptions options;
    options.max_iterations = 60;
    options.use_huber = false;

    const pwmp::BAResult result = pwmp::runPointLineBA(data, options);
    check(result.ok, "clean point-line BA runs");
    check(result.ok && result.num_edges > 0,
          "clean point-line BA has edges");
    if (result.ok) {
      const pwmp::PoseMetrics pm =
          pwmp::evaluatePoses(result.poses, data.poses_gt);
      const pwmp::PointMetrics ptm = pwmp::evaluatePoints(
          result.points, result.point_ids, data.points_gt);
      const pwmp::LineMetrics lm = pwmp::evaluateLines(
          result.line_dirs, result.line_closest, result.line_ids,
          data.lines_gt);
      check(pm.ape_aligned_rmse < 1e-6,
            "clean point-line BA APE < 1e-6 (" +
                std::to_string(pm.ape_aligned_rmse) + ")");
      check(ptm.rmse_aligned < 1e-6,
            "clean point-line BA point RMSE < 1e-6 (" +
                std::to_string(ptm.rmse_aligned) + ")");
      check(lm.dir_max_rad < 1e-6 && lm.dist_max_m < 1e-6,
            "clean point-line BA line error < 1e-6");
      check(result.final_chi2 < 1e-9,
            "clean point-line BA chi2 < 1e-9 (" +
                std::to_string(result.final_chi2) + ")");
      check(allFinite(result.poses), "clean point-line BA poses are finite");
    }
  }

  {
    pwmp::GeneratorParams params = cleanParams();
    params.seed = 7;
    params.num_frames = 20;
    params.num_points = 100;
    params.num_lines = 50;
    params.pixel_noise = 1.0;
    params.rot_noise_deg = 1.0;
    params.trans_noise = 0.05;
    pwmp::DataGenerator generator(params);
    generator.generate();
    const pwmp::Dataset data = makeDataset(generator);

    pwmp::BAOptions options;
    options.max_iterations = 80;
    options.use_huber = false;

    const pwmp::PoseMetrics init_free = pwmp::evaluatePoses(
        freePoses(data.poses_init), freePoses(data.poses_gt));
    const pwmp::BAResult result = pwmp::runPointLineBA(data, options);
    check(result.ok, "noisy point-line BA runs");
    if (result.ok) {
      const pwmp::PoseMetrics pm_free = pwmp::evaluatePoses(
          freePoses(result.poses), freePoses(data.poses_gt));
      check(result.final_chi2 < result.initial_chi2,
            "noisy point-line BA reduces chi2");
      check(pm_free.ape_aligned_rmse < init_free.ape_aligned_rmse,
            "noisy point-line BA improves free-frame APE");
      check(allFinite(result.poses), "noisy point-line BA poses are finite");
    }
  }
}

void testNoisyBA() {
  pwmp::GeneratorParams params = cleanParams();
  params.seed = 7;
  params.num_frames = 20;
  params.num_points = 100;
  params.num_lines = 50;
  params.pixel_noise = 1.0;
  params.rot_noise_deg = 1.0;
  params.trans_noise = 0.05;
  pwmp::DataGenerator generator(params);
  generator.generate();
  const pwmp::Dataset data = makeDataset(generator);

  pwmp::BAOptions options;
  options.max_iterations = 80;
  options.use_huber = false;

  const pwmp::PoseMetrics init_free = pwmp::evaluatePoses(
      freePoses(data.poses_init), freePoses(data.poses_gt));

  const pwmp::BAResult point_ba = pwmp::runPointBA(data, options);
  check(point_ba.ok, "noisy point BA runs");
  if (point_ba.ok) {
    const pwmp::PoseMetrics pm_free =
        pwmp::evaluatePoses(freePoses(point_ba.poses),
                            freePoses(data.poses_gt));
    check(point_ba.final_chi2 < point_ba.initial_chi2,
          "noisy point BA reduces chi2");
    check(pm_free.ape_aligned_rmse < init_free.ape_aligned_rmse,
          "noisy point BA improves free-frame APE");
    check(allFinite(point_ba.poses), "noisy point BA poses are finite");
  }

  const pwmp::BAResult line_ba = pwmp::runLineBA(data, options);
  check(line_ba.ok, "noisy line BA runs");
  if (line_ba.ok) {
    const pwmp::LineMetrics lm = pwmp::evaluateLines(
        line_ba.line_dirs, line_ba.line_closest, line_ba.line_ids,
        data.lines_gt);
    check(line_ba.final_chi2 < line_ba.initial_chi2,
          "noisy line BA reduces chi2");
    check(std::isfinite(lm.dir_mean_rad) && std::isfinite(lm.dist_mean_m),
          "noisy line BA metrics are finite");
    check(allFinite(line_ba.poses), "noisy line BA poses are finite");
  }
}

void testPerturbedInitialization() {
  pwmp::GeneratorParams params;
  params.seed = 11;
  params.num_frames = 20;
  params.num_points = 100;
  params.num_lines = 50;
  params.pixel_noise = 0.2;  // validate the optimizer below the 1 px noise floor
  params.rot_noise_deg = 0.0;
  params.trans_noise = 0.0;
  pwmp::DataGenerator generator(params);
  generator.generate();
  const pwmp::Dataset data = makeDataset(generator);

  std::mt19937 rng(2024);
  std::normal_distribution<double> point_noise(0.0, 0.3);
  std::vector<Eigen::Vector3d> init_points(data.points_gt.size());
  for (size_t i = 0; i < data.points_gt.size(); ++i) {
    init_points[i] = data.points_gt[i] +
                     Eigen::Vector3d(point_noise(rng), point_noise(rng),
                                     point_noise(rng));
  }

  const double pi = std::acos(-1.0);
  std::normal_distribution<double> angle_noise(0.0, 5.0 * pi / 180.0);
  std::normal_distribution<double> position_noise(0.0, 0.3);
  std::uniform_real_distribution<double> axis_noise(-1.0, 1.0);
  std::vector<Eigen::Vector3d> init_dirs(data.lines_gt.size());
  std::vector<Eigen::Vector3d> init_closest(data.lines_gt.size());
  for (size_t i = 0; i < data.lines_gt.size(); ++i) {
    const Eigen::Vector3d d_gt =
        (data.lines_gt[i].p1 - data.lines_gt[i].p0).normalized();
    const Eigen::Vector3d m_gt = data.lines_gt[i].p0.cross(d_gt);
    const Eigen::Vector3d q_gt = d_gt.cross(m_gt);

    Eigen::Vector3d axis(axis_noise(rng), axis_noise(rng), axis_noise(rng));
    if (axis.norm() < 1e-9) axis = Eigen::Vector3d::UnitX();
    axis.normalize();
    const Eigen::Matrix3d dR =
        Eigen::AngleAxisd(angle_noise(rng), axis).toRotationMatrix();
    Eigen::Vector3d d = (dR * d_gt).normalized();
    Eigen::Vector3d q = q_gt + Eigen::Vector3d(position_noise(rng),
                                               position_noise(rng),
                                               position_noise(rng));
    q -= q.dot(d) * d;
    init_dirs[i] = d;
    init_closest[i] = q;
  }

  pwmp::BAOptions options;
  options.max_iterations = 100;
  options.use_huber = false;

  const pwmp::BAResult point_ba =
      pwmp::runPointBA(data, options, &init_points);
  check(point_ba.ok, "perturbed-init point BA runs");
  if (point_ba.ok) {
    const pwmp::PointMetrics before = pwmp::evaluatePoints(
        point_ba.initial_points, point_ba.initial_point_ids, data.points_gt);
    const pwmp::PointMetrics after = pwmp::evaluatePoints(
        point_ba.points, point_ba.point_ids, data.points_gt);
    check(before.rmse > 0.2 && after.rmse < 0.5 * before.rmse,
          "point BA refines a 0.3 m perturbed point init (" +
              std::to_string(before.rmse) + " -> " +
              std::to_string(after.rmse) + ")");
    check(point_ba.final_chi2 < point_ba.initial_chi2,
          "perturbed-init point BA reduces chi2");
  }

  const pwmp::BAResult line_ba =
      pwmp::runLineBA(data, options, &init_dirs, &init_closest);
  check(line_ba.ok, "perturbed-init line BA runs");
  if (line_ba.ok) {
    const pwmp::LineMetrics before = pwmp::evaluateLines(
        line_ba.initial_line_dirs, line_ba.initial_line_closest,
        line_ba.initial_line_ids, data.lines_gt);
    const pwmp::LineMetrics after = pwmp::evaluateLines(
        line_ba.line_dirs, line_ba.line_closest, line_ba.line_ids,
        data.lines_gt);
    check(before.dir_mean_rad > 0.02 &&
              after.dir_mean_rad < 0.5 * before.dir_mean_rad,
          "line BA refines perturbed direction init (" +
              std::to_string(before.dir_mean_rad) + " -> " +
              std::to_string(after.dir_mean_rad) + ")");
    check(before.dist_mean_m > 0.1 &&
              after.dist_mean_m < 0.5 * before.dist_mean_m,
          "line BA refines perturbed position init (" +
              std::to_string(before.dist_mean_m) + " -> " +
              std::to_string(after.dist_mean_m) + ")");
    check(line_ba.final_chi2 < line_ba.initial_chi2,
          "perturbed-init line BA reduces chi2");
  }
}

}  // namespace

int main() {
  testCleanBA();
  testNoisyBA();
  testJointBA();
  testPerturbedInitialization();
  std::cout << "\n" << (g_failures == 0 ? "全部测试通过" : "存在失败用例")
            << "\n";
  return g_failures == 0 ? 0 : 1;
}
