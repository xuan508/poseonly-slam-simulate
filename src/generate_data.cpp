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
      << "  --rot-noise DEG         初始位姿旋转噪声标准差 (默认 1.0)\n"
      << "  --trans-noise M         初始位姿光心平移噪声标准差 (默认 0.05)\n"
      << "  --seed S                随机种子 (默认 42)\n"
      << "  --min-obs K             统计可用特征的最少观测数 (默认 2)\n"
      << "  --min-line-length PX    线段最短投影像素长度 (默认 20)\n"
      << "  --traj-length M         轨迹长度 (默认 8.0)\n"
      << "  --traj-center-x X       轨迹中心 x (默认 0.0)\n"
      << "  --traj-mode MODE        forward | lookat (默认 forward)\n"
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
      } else if (arg == "--traj-length") {
        params.traj_length = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--traj-center-x") {
        params.traj_center_x = std::stod(requireValue(i, argc, argv, arg));
      } else if (arg == "--traj-mode") {
        const std::string mode = requireValue(i, argc, argv, arg);
        if (mode == "forward") {
          params.traj_mode = pwmp::TrajectoryMode::kForward;
        } else if (mode == "lookat") {
          params.traj_mode = pwmp::TrajectoryMode::kLookAt;
        } else {
          std::cerr << "未知轨迹模式: " << mode << " (可选 forward/lookat)\n";
          return 1;
        }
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
