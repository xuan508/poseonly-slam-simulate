#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "pwmp/data_generator.h"
#include "pwmp/evaluator.h"
#include "pwmp/pose_only.h"
#include "pwmp/pose_only_fusion.h"
#include "pwmp/pose_only_line.h"
#include "pwmp/pose_only_ls.h"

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

pwmp::GeneratorParams pointParams() {
  pwmp::GeneratorParams params;
  params.seed = 123;
  params.num_frames = 8;
  params.num_points = 80;
  params.num_lines = 0;
  params.pixel_noise = 0.0;
  params.rot_noise_deg = 0.0;
  params.trans_noise = 0.0;
  // B/F are selected per point from its own observations, so the default
  // 8 m forward trajectory (with visibility variation) is usable.
  return params;
}

pwmp::GeneratorParams lineParams() {
  pwmp::GeneratorParams params;
  params.seed = 123;
  params.num_frames = 8;
  params.num_points = 0;
  params.num_lines = 20;
  params.pixel_noise = 0.0;
  params.rot_noise_deg = 0.0;
  params.trans_noise = 0.0;
  return params;
}

void testLineUnweightedClean() {
  pwmp::DataGenerator generator(lineParams());
  generator.generate();
  const pwmp::Dataset data = makeDataset(generator);

  pwmp::LineLsOptions options;
  options.max_iterations = 50;
  options.use_huber = false;

  const pwmp::PoseOnlyResult result =
      pwmp::runLineUnweightedPoseOnly(data, options);
  check(result.ok, "clean line-unweighted pose-only runs");
  check(result.ok && result.num_edges > 0,
        "clean line-unweighted pose-only has edges");
  if (!result.ok) return;

  const pwmp::PoseMetrics pm =
      pwmp::evaluatePoses(result.poses, data.poses_gt);
  const pwmp::LineMetrics lm = pwmp::evaluateLines(
      result.line_dirs, result.line_closest, result.line_ids, data.lines_gt);
  check(pm.ape_aligned_rmse < 1e-6,
        "clean line-unweighted APE < 1e-6 (" +
            std::to_string(pm.ape_aligned_rmse) + ")");
  check(lm.dir_max_rad < 1e-6 && lm.dist_max_m < 1e-6,
        "clean line-unweighted line error < 1e-6");
  check(result.final_chi2 < 1e-9,
        "clean line-unweighted chi2 < 1e-9 (" +
            std::to_string(result.final_chi2) + ")");
  check(allFinite(result.poses), "clean line-unweighted poses are finite");
}

void testLineUnweightedNoisy() {
  pwmp::GeneratorParams params = lineParams();
  params.seed = 9;
  params.num_frames = 20;
  params.num_lines = 50;
  params.pixel_noise = 1.0;
  params.rot_noise_deg = 1.0;
  params.trans_noise = 0.05;
  pwmp::DataGenerator generator(params);
  generator.generate();
  const pwmp::Dataset data = makeDataset(generator);

  pwmp::LineLsOptions options;
  options.max_iterations = 50;
  options.use_huber = false;

  const pwmp::PoseMetrics init_free = pwmp::evaluatePoses(
      freePoses(data.poses_init), freePoses(data.poses_gt));
  const pwmp::PoseOnlyResult result =
      pwmp::runLineUnweightedPoseOnly(data, options);
  check(result.ok, "noisy line-unweighted pose-only runs");
  if (!result.ok) return;

  const pwmp::PoseMetrics pm_free =
      pwmp::evaluatePoses(freePoses(result.poses), freePoses(data.poses_gt));
  const pwmp::LineMetrics lm = pwmp::evaluateLines(
      result.line_dirs, result.line_closest, result.line_ids, data.lines_gt);
  check(result.final_chi2 < result.initial_chi2,
        "noisy line-unweighted reduces chi2");
  check(pm_free.ape_aligned_rmse < init_free.ape_aligned_rmse,
        "noisy line-unweighted improves free-frame APE (" +
            std::to_string(init_free.ape_aligned_rmse) + " -> " +
            std::to_string(pm_free.ape_aligned_rmse) + ")");
  check(std::isfinite(lm.dir_mean_rad) && std::isfinite(lm.dist_mean_m),
        "noisy line-unweighted line metrics are finite");
  check(allFinite(result.poses), "noisy line-unweighted poses are finite");
}

void testLineWeightedClean() {
  pwmp::DataGenerator generator(lineParams());
  generator.generate();
  const pwmp::Dataset data = makeDataset(generator);

  pwmp::LineLsOptions options;
  options.max_iterations = 20;
  options.use_huber = false;

  const pwmp::PoseOnlyResult result =
      pwmp::runLineWeightedPoseOnly(data, options);
  check(result.ok, "clean line-weighted pose-only runs");
  check(result.ok && result.num_edges > 0,
        "clean line-weighted pose-only has edges");
  if (!result.ok) return;

  const pwmp::PoseMetrics pm =
      pwmp::evaluatePoses(result.poses, data.poses_gt);
  const pwmp::LineMetrics lm = pwmp::evaluateLines(
      result.line_dirs, result.line_closest, result.line_ids, data.lines_gt);
  check(pm.ape_aligned_rmse < 1e-6,
        "clean line-weighted APE < 1e-6 (" +
            std::to_string(pm.ape_aligned_rmse) + ")");
  check(lm.dir_max_rad < 1e-6 && lm.dist_max_m < 1e-6,
        "clean line-weighted line error < 1e-6");
  check(result.final_chi2 < 1e-5,
        "clean line-weighted chi2 < 1e-5 (" +
            std::to_string(result.final_chi2) + ")");
  check(allFinite(result.poses), "clean line-weighted poses are finite");
}

void testLineWeightedNoisy() {
  pwmp::GeneratorParams params = lineParams();
  params.seed = 9;
  params.num_frames = 20;
  params.num_lines = 50;
  params.pixel_noise = 1.0;
  params.rot_noise_deg = 1.0;
  params.trans_noise = 0.05;
  pwmp::DataGenerator generator(params);
  generator.generate();
  const pwmp::Dataset data = makeDataset(generator);

  pwmp::LineLsOptions options;
  options.max_iterations = 50;
  options.use_huber = false;

  const pwmp::PoseOnlyResult result =
      pwmp::runLineWeightedPoseOnly(data, options);
  check(result.ok, "noisy line-weighted pose-only runs");
  if (!result.ok) return;

  const pwmp::LineMetrics lm = pwmp::evaluateLines(
      result.line_dirs, result.line_closest, result.line_ids, data.lines_gt);
  check(result.final_chi2 < result.initial_chi2,
        "noisy line-weighted reduces chi2");
  check(std::isfinite(lm.dir_mean_rad) && std::isfinite(lm.dist_mean_m),
        "noisy line-weighted line metrics are finite");
  check(allFinite(result.poses), "noisy line-weighted poses are finite");
}

pwmp::GeneratorParams fusionParams() {
  pwmp::GeneratorParams params;
  params.seed = 123;
  params.num_frames = 8;
  params.num_points = 80;
  params.num_lines = 20;
  params.pixel_noise = 0.0;
  params.rot_noise_deg = 0.0;
  params.trans_noise = 0.0;
  return params;
}

void testFusionClean() {
  pwmp::DataGenerator generator(fusionParams());
  generator.generate();
  const pwmp::Dataset data = makeDataset(generator);

  for (pwmp::FusionInnerMethod inner :
       {pwmp::FusionInnerMethod::kUnweighted,
        pwmp::FusionInnerMethod::kWeighted}) {
    const std::string tag =
        inner == pwmp::FusionInnerMethod::kUnweighted ? "unweighted"
                                                      : "weighted";
    pwmp::FusionLsOptions options;
    options.max_iterations = 20;
    options.use_huber = false;
    options.inner_method = inner;

    const pwmp::PoseOnlyResult result =
        pwmp::runPointLinePoseOnly(data, options);
    check(result.ok, "clean point-line " + tag + " pose-only runs");
    check(result.ok && result.num_edges > 0,
          "clean point-line " + tag + " has edges");
    if (!result.ok) continue;

    const pwmp::PoseMetrics pm =
        pwmp::evaluatePoses(result.poses, data.poses_gt);
    const pwmp::PointMetrics ptm =
        pwmp::evaluatePoints(result.points, result.point_ids, data.points_gt);
    const pwmp::LineMetrics lm = pwmp::evaluateLines(
        result.line_dirs, result.line_closest, result.line_ids, data.lines_gt);
    check(pm.ape_aligned_rmse < 1e-6,
          "clean point-line " + tag + " APE < 1e-6");
    check(ptm.rmse_aligned < 1e-6,
          "clean point-line " + tag + " point RMSE < 1e-6");
    check(lm.dir_max_rad < 1e-6 && lm.dist_max_m < 1e-6,
          "clean point-line " + tag + " line error < 1e-6");
    const double chi2_limit =
        inner == pwmp::FusionInnerMethod::kWeighted ? 1e-5 : 1e-9;
    check(result.final_chi2 < chi2_limit,
          "clean point-line " + tag + " chi2 below tolerance");
    check(allFinite(result.poses),
          "clean point-line " + tag + " poses are finite");
  }
}

void testFusionNoisy() {
  for (pwmp::FusionInnerMethod inner :
       {pwmp::FusionInnerMethod::kUnweighted,
        pwmp::FusionInnerMethod::kWeighted}) {
    const std::string tag =
        inner == pwmp::FusionInnerMethod::kUnweighted ? "unweighted"
                                                      : "weighted";
    pwmp::GeneratorParams params = fusionParams();
    params.seed = 9;
    params.num_frames = 20;
    params.num_points = 100;
    params.num_lines = 50;
    params.pixel_noise = 1.0;
    params.rot_noise_deg = 1.0;
    params.trans_noise = 0.05;
    pwmp::DataGenerator generator(params);
    generator.generate();
    const pwmp::Dataset data = makeDataset(generator);

    pwmp::FusionLsOptions options;
    options.max_iterations = 20;
    options.use_huber = false;
    options.inner_method = inner;

    const pwmp::PoseMetrics init_free = pwmp::evaluatePoses(
        freePoses(data.poses_init), freePoses(data.poses_gt));
    const pwmp::PoseOnlyResult result =
        pwmp::runPointLinePoseOnly(data, options);
    check(result.ok, "noisy point-line " + tag + " pose-only runs");
    if (!result.ok) continue;

    const pwmp::PoseMetrics pm_free =
        pwmp::evaluatePoses(freePoses(result.poses), freePoses(data.poses_gt));
    const pwmp::PointMetrics ptm =
        pwmp::evaluatePoints(result.points, result.point_ids, data.points_gt);
    const pwmp::LineMetrics lm = pwmp::evaluateLines(
        result.line_dirs, result.line_closest, result.line_ids, data.lines_gt);
    check(result.final_chi2 < result.initial_chi2,
          "noisy point-line " + tag + " reduces chi2");
    if (inner == pwmp::FusionInnerMethod::kUnweighted) {
      check(pm_free.ape_aligned_rmse < init_free.ape_aligned_rmse,
            "noisy point-line unweighted improves free-frame APE");
    }
    check(std::isfinite(ptm.rmse_aligned) && std::isfinite(lm.dir_mean_rad),
          "noisy point-line " + tag + " metrics are finite");
    check(allFinite(result.poses),
          "noisy point-line " + tag + " poses are finite");
  }
}

void testClean() {
  pwmp::DataGenerator generator(pointParams());
  generator.generate();
  const pwmp::Dataset data = makeDataset(generator);

  pwmp::PoseOnlyOptions options;
  options.max_iterations = 50;
  options.use_huber = false;

  const pwmp::PoseOnlyResult result =
      pwmp::runOriginalThreeFramePoseOnly(data, options);
  check(result.ok, "clean three-frame pose-only runs");
  check(result.ok && result.num_edges > 0,
        "clean three-frame pose-only has edges");
  if (!result.ok) return;

  const pwmp::PoseMetrics pm =
      pwmp::evaluatePoses(result.poses, data.poses_gt);
  const pwmp::PointMetrics ptm =
      pwmp::evaluatePoints(result.points, result.point_ids, data.points_gt);
  check(pm.ape_aligned_rmse < 1e-6,
        "clean three-frame APE < 1e-6 (" +
            std::to_string(pm.ape_aligned_rmse) + ")");
  check(ptm.rmse_aligned < 1e-6,
        "clean three-frame reconstructed point RMSE < 1e-6 (" +
            std::to_string(ptm.rmse_aligned) + ")");
  check(result.final_chi2 < 1e-9,
        "clean three-frame chi2 < 1e-9 (" +
            std::to_string(result.final_chi2) + ")");
  check(allFinite(result.poses), "clean three-frame poses are finite");
  check(samePose(result.poses.front(), data.poses_init.front()),
        "clean three-frame keeps the gauge frame fixed");
  const double baseline0 =
      (data.poses_init.back().cameraCenter() -
       data.poses_init.front().cameraCenter())
          .norm();
  const double baseline =
      (result.poses.back().cameraCenter() -
       result.poses.front().cameraCenter())
          .norm();
  check(std::abs(baseline - baseline0) < 1e-6,
        "clean three-frame preserves the gauge baseline");
}

void testPoseNoiseExactObservations() {
  pwmp::GeneratorParams params = pointParams();
  params.seed = 7;
  params.num_frames = 20;
  params.num_points = 120;
  params.pixel_noise = 0.0;
  params.rot_noise_deg = 1.0;
  params.trans_noise = 0.05;
  pwmp::DataGenerator generator(params);
  generator.generate();
  const pwmp::Dataset data = makeDataset(generator);

  pwmp::PoseOnlyOptions options;
  options.max_iterations = 100;
  options.use_huber = false;

  const pwmp::PoseMetrics init_free = pwmp::evaluatePoses(
      freePoses(data.poses_init), freePoses(data.poses_gt));
  const pwmp::PoseOnlyResult result =
      pwmp::runOriginalThreeFramePoseOnly(data, options);
  check(result.ok, "pose-noise/exact-obs three-frame runs");
  if (!result.ok) return;

  const pwmp::PoseMetrics pm_free =
      pwmp::evaluatePoses(freePoses(result.poses), freePoses(data.poses_gt));
  check(result.final_chi2 < result.initial_chi2,
        "pose-noise/exact-obs three-frame reduces chi2");
  check(pm_free.ape_aligned_rmse < init_free.ape_aligned_rmse,
        "pose-noise/exact-obs three-frame improves free-frame APE (" +
            std::to_string(init_free.ape_aligned_rmse) + " -> " +
            std::to_string(pm_free.ape_aligned_rmse) + ")");
  check(allFinite(result.poses), "pose-noise/exact-obs poses are finite");
}

void testPointUnweightedClean() {
  pwmp::DataGenerator generator(pointParams());
  generator.generate();
  const pwmp::Dataset data = makeDataset(generator);

  pwmp::PointLsOptions options;
  options.max_iterations = 50;
  options.use_huber = false;

  const pwmp::PoseOnlyResult result =
      pwmp::runPointUnweightedPoseOnly(data, options);
  check(result.ok, "clean point-unweighted pose-only runs");
  check(result.ok && result.num_edges > 0,
        "clean point-unweighted pose-only has edges");
  if (!result.ok) return;

  const pwmp::PoseMetrics pm =
      pwmp::evaluatePoses(result.poses, data.poses_gt);
  const pwmp::PointMetrics ptm =
      pwmp::evaluatePoints(result.points, result.point_ids, data.points_gt);
  check(pm.ape_aligned_rmse < 1e-6,
        "clean point-unweighted APE < 1e-6 (" +
            std::to_string(pm.ape_aligned_rmse) + ")");
  check(ptm.rmse_aligned < 1e-6,
        "clean point-unweighted point RMSE < 1e-6 (" +
            std::to_string(ptm.rmse_aligned) + ")");
  check(result.final_chi2 < 1e-9,
        "clean point-unweighted chi2 < 1e-9 (" +
            std::to_string(result.final_chi2) + ")");
  check(allFinite(result.poses), "clean point-unweighted poses are finite");

  const Eigen::Vector3d c0 =
      -result.poses.front().R_cw.transpose() * result.poses.front().t_cw;
  const Eigen::Vector3d cl =
      -result.poses.back().R_cw.transpose() * result.poses.back().t_cw;
  check(std::abs((cl - c0).norm() - (data.poses_gt.back().cameraCenter() -
                                     data.poses_gt.front().cameraCenter())
                                        .norm()) < 1e-6,
        "clean point-unweighted preserves the gauge baseline");
}

void testPointUnweightedNoisy() {
  pwmp::GeneratorParams params = pointParams();
  params.seed = 9;
  params.num_frames = 20;
  params.num_points = 120;
  params.pixel_noise = 1.0;
  params.rot_noise_deg = 1.0;
  params.trans_noise = 0.05;
  pwmp::DataGenerator generator(params);
  generator.generate();
  const pwmp::Dataset data = makeDataset(generator);

  pwmp::PointLsOptions options;
  options.max_iterations = 80;
  options.use_huber = false;

  const pwmp::PoseMetrics init_free = pwmp::evaluatePoses(
      freePoses(data.poses_init), freePoses(data.poses_gt));
  const pwmp::PoseOnlyResult result =
      pwmp::runPointUnweightedPoseOnly(data, options);
  check(result.ok, "noisy point-unweighted pose-only runs");
  if (!result.ok) return;

  const pwmp::PoseMetrics pm_free =
      pwmp::evaluatePoses(freePoses(result.poses), freePoses(data.poses_gt));
  const pwmp::PointMetrics ptm =
      pwmp::evaluatePoints(result.points, result.point_ids, data.points_gt);
  check(result.final_chi2 < result.initial_chi2,
        "noisy point-unweighted reduces chi2");
  check(pm_free.ape_aligned_rmse < init_free.ape_aligned_rmse,
        "noisy point-unweighted improves free-frame APE (" +
            std::to_string(init_free.ape_aligned_rmse) + " -> " +
            std::to_string(pm_free.ape_aligned_rmse) + ")");
  check(std::isfinite(ptm.rmse_aligned),
        "noisy point-unweighted point metrics are finite");
  check(allFinite(result.poses), "noisy point-unweighted poses are finite");
}

void testPointWeightedClean() {
  pwmp::DataGenerator generator(pointParams());
  generator.generate();
  const pwmp::Dataset data = makeDataset(generator);

  pwmp::PointLsOptions options;
  options.max_iterations = 20;
  options.use_huber = false;

  const pwmp::PoseOnlyResult result =
      pwmp::runPointWeightedPoseOnly(data, options);
  check(result.ok, "clean point-weighted pose-only runs");
  check(result.ok && result.num_edges > 0,
        "clean point-weighted pose-only has edges");
  if (!result.ok) return;

  const pwmp::PoseMetrics pm =
      pwmp::evaluatePoses(result.poses, data.poses_gt);
  const pwmp::PointMetrics ptm =
      pwmp::evaluatePoints(result.points, result.point_ids, data.points_gt);
  check(pm.ape_aligned_rmse < 1e-6,
        "clean point-weighted APE < 1e-6 (" +
            std::to_string(pm.ape_aligned_rmse) + ")");
  check(ptm.rmse_aligned < 1e-6,
        "clean point-weighted point RMSE < 1e-6 (" +
            std::to_string(ptm.rmse_aligned) + ")");
  // PWMP pairwise fusion has slightly more floating-point error than the
  // linear LS, so use a looser (still negligible) chi2 threshold.
  check(result.final_chi2 < 1e-5,
        "clean point-weighted chi2 < 1e-5 (" +
            std::to_string(result.final_chi2) + ")");
  check(allFinite(result.poses), "clean point-weighted poses are finite");
}

void testPointWeightedNoisy() {
  pwmp::GeneratorParams params = pointParams();
  params.seed = 9;
  params.num_frames = 20;
  params.num_points = 120;
  params.pixel_noise = 1.0;
  params.rot_noise_deg = 1.0;
  params.trans_noise = 0.05;
  pwmp::DataGenerator generator(params);
  generator.generate();
  const pwmp::Dataset data = makeDataset(generator);

  pwmp::PointLsOptions options;
  options.max_iterations = 20;
  options.use_huber = false;

  const pwmp::PoseMetrics init_free = pwmp::evaluatePoses(
      freePoses(data.poses_init), freePoses(data.poses_gt));
  const pwmp::PoseOnlyResult result =
      pwmp::runPointWeightedPoseOnly(data, options);
  check(result.ok, "noisy point-weighted pose-only runs");
  if (!result.ok) return;

  const pwmp::PoseMetrics pm_free =
      pwmp::evaluatePoses(freePoses(result.poses), freePoses(data.poses_gt));
  const pwmp::PointMetrics ptm =
      pwmp::evaluatePoints(result.points, result.point_ids, data.points_gt);
  check(result.final_chi2 < result.initial_chi2,
        "noisy point-weighted reduces chi2");
  check(pm_free.ape_aligned_rmse < init_free.ape_aligned_rmse,
        "noisy point-weighted improves free-frame APE (" +
            std::to_string(init_free.ape_aligned_rmse) + " -> " +
            std::to_string(pm_free.ape_aligned_rmse) + ")");
  check(std::isfinite(ptm.rmse_aligned),
        "noisy point-weighted point metrics are finite");
  check(allFinite(result.poses), "noisy point-weighted poses are finite");
}

void testNoisy() {
  pwmp::GeneratorParams params = pointParams();
  params.seed = 9;
  params.num_frames = 20;
  params.num_points = 120;
  params.pixel_noise = 1.0;
  params.rot_noise_deg = 1.0;
  params.trans_noise = 0.05;
  pwmp::DataGenerator generator(params);
  generator.generate();
  const pwmp::Dataset data = makeDataset(generator);

  pwmp::PoseOnlyOptions options;
  options.max_iterations = 100;
  options.use_huber = false;

  const pwmp::PoseMetrics init_free = pwmp::evaluatePoses(
      freePoses(data.poses_init), freePoses(data.poses_gt));
  const pwmp::PoseOnlyResult result =
      pwmp::runOriginalThreeFramePoseOnly(data, options);
  check(result.ok, "noisy three-frame pose-only runs");
  if (!result.ok) return;

  const pwmp::PoseMetrics pm_free =
      pwmp::evaluatePoses(freePoses(result.poses), freePoses(data.poses_gt));
  const pwmp::PointMetrics ptm =
      pwmp::evaluatePoints(result.points, result.point_ids, data.points_gt);
  check(result.final_chi2 < result.initial_chi2,
        "noisy three-frame pose-only reduces chi2");
  check(pm_free.ape_aligned_rmse < init_free.ape_aligned_rmse,
        "noisy three-frame pose-only improves free-frame APE");
  check(std::isfinite(ptm.rmse_aligned),
        "noisy three-frame reconstructed points are finite");
  check(allFinite(result.poses), "noisy three-frame poses are finite");
}

}  // namespace

int main() {
  testClean();
  testPoseNoiseExactObservations();
  testNoisy();
  testPointUnweightedClean();
  testPointUnweightedNoisy();
  testPointWeightedClean();
  testPointWeightedNoisy();
  testLineUnweightedClean();
  testLineUnweightedNoisy();
  testLineWeightedClean();
  testLineWeightedNoisy();
  testFusionClean();
  testFusionNoisy();
  std::cout << "\n" << (g_failures == 0 ? "全部测试通过" : "存在失败用例")
            << "\n";
  return g_failures == 0 ? 0 : 1;
}
