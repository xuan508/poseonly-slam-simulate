#include <cstdlib>
#include <iostream>
#include <string>

#include "pwmp/data_generator.h"

namespace {

void printUsage(const char* prog) {
  std::cout
      << "用法: " << prog << " [选项]\n"
      << "  --out DIR               输出目录 (默认 data/dataset)\n"
      << "  --frames M              帧数 (默认 50)\n"
      << "  --points N              3D 点数量 (默认 200)\n"
      << "  --lines L               3D 线段数量 (默认 50)\n"
      << "  --noise SIGMA           像素噪声标准差 (默认 1.0)\n"
      << "  --point-noise PX        点像素噪声 (默认沿用 --noise)\n"
      << "  --line-noise PX         线端点像素噪声 (默认沿用 --noise)\n"
      << "  --scene MODE            box | corridor | room (默认 box)\n"
      << "  --line-dir MODE         random | axis (box 模式, 默认 random)\n"
      << "  --line-length-min M     线最小 3D 长度 (默认 0.3)\n"
      << "  --line-length-max M     线最大 3D 长度 (0=不限)\n"
      << "  --line-clutter-ratio R  走廊模式随机杂乱线比例 (默认 0.3)\n"
      << "  --point-obs-keep R      点观测保留比例 (0~1, 默认 1)\n"
      << "  --rot-noise DEG         初始位姿旋转噪声标准差 (默认 1.0)\n"
      << "  --trans-noise M         初始位姿光心平移噪声标准差 (默认 0.05)\n"
      << "  --seed S                随机种子 (默认 42)\n"
      << "  --min-obs K             统计可用特征的最少观测数 (默认 2)\n"
      << "  --min-line-length PX    线段最短投影像素长度 (默认 20)\n"
      << "  --traj-length M         轨迹长度 (默认 8.0)\n"
      << "  --traj-center-x X       轨迹中心 x (默认 0.0)\n"
      << "  --traj-z-sway M         轨迹 z 方向正弦摆幅 (默认 1.0)\n"
      << "  --traj-mode MODE        forward | lookat | corridor (默认 forward)\n"
      << "  --corridor-width M      走廊宽度 (默认 3.0)\n"
      << "  --corridor-height M     走廊高度 (默认 2.6)\n"
      << "  --corridor-length M     走廊长度 (默认 12.0)\n"
      << "  --corridor-z-start M    特征采样起始 z (默认 1.0)\n"
      << "  --corridor-sway-x M     前向轨迹横向摆幅 (默认 0.3)\n"
      << "  --corridor-sway-y M     前向轨迹纵向摆幅 (默认 0.1)\n"
      << "  --yaw-amp DEG           yaw 振幅 (默认 4.0)\n"
      << "  --pitch-amp DEG         pitch 振幅 (默认 2.0)\n"
      << "  --roll-amp DEG          roll 振幅 (默认 1.0)\n"
      << "  --obstacles K           走廊内立柱数量 (默认 2)\n"
      << "  --occlusion             开启射线遮挡测试 (默认开启)\n"
      << "  --no-occlusion          关闭射线遮挡测试\n"
      << "  --point-outlier-ratio R 点观测外点比例 (默认 0)\n"
      << "  --line-outlier-ratio R  线观测外点比例 (默认 0)\n"
      << "  --point-outlier-px PX   点外点误差标准差 (默认 30 px)\n"
      << "  --line-outlier-px PX    线外点误差标准差 (默认 30 px)\n"
      << "  --point-track-loss P    点逐可见帧丢失概率 (默认 0)\n"
      << "  --point-track-recover P 点丢失后恢复概率 (默认 0.2)\n"
      << "  --line-track-loss P     线逐可见帧丢失概率 (默认 0)\n"
      << "  --line-track-recover P  线丢失后恢复概率 (默认 0.2)\n"
      << "  --line-perp-noise PX    线端点共同法向噪声 (默认沿用各向同性)\n"
      << "  --line-along-noise PX   线端点沿线独立噪声 (默认沿用各向同性)\n"
      << "  --texture-blank-regions K 局部低纹理矩形数量 (默认 0)\n"
      << "  --texture-blank-reject R  低纹理区点采样拒绝概率 (默认 0.9)\n"
      << "  --look-at X Y Z         lookat 模式的目标点 (默认 0 0 5.5)\n"
      << "  --box-min X Y Z         场景包围盒最小值 (默认 -2 -1 3)\n"
      << "  --box-max X Y Z         场景包围盒最大值 (默认 2 1 8)\n"
      << "  --fx F                  焦距 fx (默认 500)\n"
      << "  --fy F                  焦距 fy (默认 500)\n"
      << "  --help                  显示本帮助\n";
}

std::string requireValue(int& i, int argc, char** argv,
                         const std::string& option) {
  if (i + 1 >= argc) {
    std::cerr << "缺少参数: " << option << "\n";
    std::exit(1);
  }
  return argv[++i];
}

Eigen::Vector3d requireVec3(int& i, int argc, char** argv,
                            const std::string& option) {
  if (i + 3 >= argc) {
    std::cerr << "缺少参数: " << option << " X Y Z\n";
    std::exit(1);
  }
  Eigen::Vector3d v;
  for (int k = 0; k < 3; ++k) v[k] = std::stod(argv[++i]);
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  pwmp::GeneratorParams params;
  std::string out_dir = "data/dataset";

  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--help" || arg == "-h") {
        printUsage(argv[0]);
        return 0;
      } else if (arg == "--out") {
        out_dir = requireValue(i, argc, argv, arg);
      } else if (arg == "--frames") {
        params.num_frames = std::stoi(requireValue(i, argc, argv, arg));
      } else if (arg == "--points") {
        params.num_points = std::stoi(requireValue(i, argc, argv, arg));
      } else if (arg == "--lines") {
        params.num_lines = std::stoi(requireValue(i, argc, argv, arg));
      } else if (arg == "--noise") {
        params.pixel_noise = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--rot-noise") {
        params.rot_noise_deg = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--trans-noise") {
        params.trans_noise = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--seed") {
        params.seed = std::stoull(requireValue(i, argc, argv, arg));
      } else if (arg == "--min-obs") {
        params.min_observations = std::stoi(requireValue(i, argc, argv, arg));
      } else if (arg == "--min-line-length") {
        params.min_line_pixel_length =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--scene") {
        const std::string mode = requireValue(i, argc, argv, arg);
        if (mode == "box") {
          params.scene_mode = pwmp::SceneMode::kBox;
        } else if (mode == "corridor") {
          params.scene_mode = pwmp::SceneMode::kCorridor;
        } else if (mode == "room") {
          params.scene_mode = pwmp::SceneMode::kRoom;
        } else {
          std::cerr << "未知 scene: " << mode
                    << " (可选 box/corridor/room)\n";
          return 1;
        }
      } else if (arg == "--line-dir") {
        const std::string mode = requireValue(i, argc, argv, arg);
        if (mode == "random") {
          params.line_dir_mode = pwmp::LineDirectionMode::kRandom;
        } else if (mode == "axis") {
          params.line_dir_mode = pwmp::LineDirectionMode::kAxis;
        } else {
          std::cerr << "未知 line-dir: " << mode << " (可选 random/axis)\n";
          return 1;
        }
      } else if (arg == "--line-length-min") {
        params.line_length_min = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--line-length-max") {
        params.line_length_max = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--line-clutter-ratio") {
        params.line_clutter_ratio =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--point-obs-keep") {
        params.point_obs_keep_ratio =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--point-noise") {
        params.point_pixel_noise =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--line-noise") {
        params.line_pixel_noise =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--traj-length") {
        params.traj_length = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--traj-center-x") {
        params.traj_center_x = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--traj-z-sway") {
        params.traj_z_sway = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--traj-mode") {
        const std::string mode = requireValue(i, argc, argv, arg);
        if (mode == "forward") {
          params.traj_mode = pwmp::TrajectoryMode::kForward;
        } else if (mode == "lookat") {
          params.traj_mode = pwmp::TrajectoryMode::kLookAt;
        } else if (mode == "corridor") {
          params.traj_mode = pwmp::TrajectoryMode::kCorridor;
        } else {
          std::cerr << "未知轨迹模式: " << mode
                    << " (可选 forward/lookat/corridor)\n";
          return 1;
        }
      } else if (arg == "--corridor-width") {
        params.corridor_width = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--corridor-height") {
        params.corridor_height = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--corridor-length") {
        params.corridor_length = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--corridor-z-start") {
        params.corridor_z_start = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--corridor-sway-x") {
        params.corridor_sway_x = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--corridor-sway-y") {
        params.corridor_sway_y = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--yaw-amp") {
        params.yaw_amplitude_deg = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--pitch-amp") {
        params.pitch_amplitude_deg = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--roll-amp") {
        params.roll_amplitude_deg = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--obstacles") {
        params.num_obstacles = std::stoi(requireValue(i, argc, argv, arg));
      } else if (arg == "--occlusion") {
        params.occlusion = true;
      } else if (arg == "--no-occlusion") {
        params.occlusion = false;
      } else if (arg == "--point-outlier-ratio") {
        params.point_outlier_ratio =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--line-outlier-ratio") {
        params.line_outlier_ratio =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--point-outlier-px") {
        params.point_outlier_px =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--line-outlier-px") {
        params.line_outlier_px =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--point-track-loss") {
        params.point_track_loss_prob =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--point-track-recover") {
        params.point_track_recover_prob =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--line-track-loss") {
        params.line_track_loss_prob =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--line-track-recover") {
        params.line_track_recover_prob =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--line-perp-noise") {
        params.line_perp_noise =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--line-along-noise") {
        params.line_along_noise =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--texture-blank-regions") {
        params.texture_blank_regions =
            std::stoi(requireValue(i, argc, argv, arg));
      } else if (arg == "--texture-blank-reject") {
        params.texture_blank_reject =
            std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--look-at") {
        params.look_at = requireVec3(i, argc, argv, arg);
      } else if (arg == "--box-min") {
        params.box_min = requireVec3(i, argc, argv, arg);
      } else if (arg == "--box-max") {
        params.box_max = requireVec3(i, argc, argv, arg);
      } else if (arg == "--fx") {
        params.K.fx = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--fy") {
        params.K.fy = std::stod(requireValue(i, argc, argv, arg));
      } else {
        std::cerr << "未知参数: " << arg << "\n";
        printUsage(argv[0]);
        return 1;
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "参数解析失败: " << e.what() << "\n";
    return 1;
  }

  if (params.num_frames < 1 || params.num_points < 0 || params.num_lines < 0) {
    std::cerr << "帧数必须 >= 1，点/线数量必须 >= 0\n";
    return 1;
  }
  if ((params.box_min.array() >= params.box_max.array()).any()) {
    std::cerr << "box_min 必须严格小于 box_max\n";
    return 1;
  }

  pwmp::DataGenerator generator(params);
  generator.generate();

  if (!generator.save(out_dir)) {
    std::cerr << "数据保存失败: " << out_dir << "\n";
    return 1;
  }

  const pwmp::GenerationStats& s = generator.stats();
  std::cout << "========== 数据生成完成 ==========\n";
  std::cout << "输出目录: " << out_dir << "\n";
  std::cout << "位姿约定: x_cam = R_cw * x_world + t_cw\n";
  std::cout << "帧数: " << generator.posesGroundTruth().size() << "\n";
  std::cout << "点: " << generator.pointsGroundTruth().size() << ", 观测 "
            << s.point_observations << ", 每点观测数 [" << s.min_point_obs
            << ", " << s.max_point_obs << "], 有观测 " << s.points_with_obs
            << ", 可用(>=" << params.min_observations << ") " << s.usable_points
            << "\n";
  std::cout << "线: " << generator.linesGroundTruth().size() << ", 观测 "
            << s.line_observations << ", 每线观测数 [" << s.min_line_obs << ", "
            << s.max_line_obs << "], 有观测 " << s.lines_with_obs
            << ", 可用(>=" << params.min_observations << ") " << s.usable_lines
            << "\n";
  if (!s.points_complete) {
    std::cout << "警告: 点数量未达到请求值\n";
  }
  if (!s.lines_complete) {
    std::cout << "警告: 线数量未达到请求值\n";
  }
  return 0;
}
