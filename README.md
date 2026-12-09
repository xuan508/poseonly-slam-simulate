# pwmp_pose_only_sim

PWMP 多视图闭式三角化 + 纯位姿优化的仿真实验工程。

**当前阶段：数据生成（点 + 线）+ Step 1–7**：点/线 BA、原始三帧约束、
点/线不加权与加权 PWMP 纯位姿，以及点线融合 BA / 融合纯位姿。

## 依赖

- CMake ≥ 3.16、C++17 编译器
- Eigen3
- g2o（仅 BA 基线需要；数据生成只依赖 Eigen）

不依赖 OpenCV / ROS。

## 坐标与位姿约定

- 世界系：x 向右，y 向上，z 向前（场景深度）
- 相机系：针孔模型，光轴 +z
- 位姿：`x_cam = R_cw * x_world + t_cw`（世界 → 相机）
- 光心：`c_w = -R_cw^T * t_cw`
- 投影：`u = fx * X/Z + cx`，`v = fy * Y/Z + cy`，要求 `Z > 0`
- 图像直线：`l = (a, b, c)`，满足 `a² + b² = 1`，`l^T [u, v, 1] = 0`；此时 `l^T [u,v,1]` 是有符号像素距离
- 3D 线段：用两个端点 `p0, p1` 表示；方向 `d = normalize(p1 - p0)`，Plücker 矩 `m = p0 × d`

## 默认场景与噪声

| 参数 | 默认值 |
|---|---|
| 帧数 | 50 |
| 3D 点 | 200 |
| 3D 线段 | 50 |
| 像素噪声 | 1.0 px（点坐标、线段两端点） |
| 初始位姿旋转噪声 | 1.0° |
| 初始位姿光心平移噪声 | 0.05 m |
| 统计"可用特征"的最少观测 | 2 帧（只用于统计，不丢弃特征） |
| 线段最短投影像素长度 | 20 px |
| 轨迹长度 | 8.0 m（x 方向跨度） |
| 轨迹横向摆幅 | 1.0 m（z 方向正弦，S 形曲线） |
| 轨迹模式 | `forward`（相机朝世界 +z，不转向） |

- 相机中心：`x ∈ [-4, 4]`，`y = 0.1·sin(πt)`，`z = 1.0·sin(2πt)`；x–z 平面内是一条 S 形曲线，不是直线；`forward` 模式下姿态固定，`lookat` 模式看向 `(0, 0, 5.5)`
- 点与线段端点：均匀分布在 `[-2,2] × [-1,1] × [3,8]`
- 初始位姿 = 真值位姿加旋转/平移噪声；求解器后续以同一组带噪初值启动

**可见性变化**：默认 50 帧 × 8 m 轨迹下，点每帧只在进入水平视场时被观测，
实际每点观测数为 `[23, 50]`，线段为 `[16, 48]`（越靠近相机/越靠轨迹边缘越少）。
这正是"可见性变化"实验需要的数据。

**场景与帧数解耦**：点和线的 3D 坐标只由 `seed` 和 `box` 决定，与 `num_frames` 无关。
用相同 `seed` 生成不同帧数的数据集时，3D 场景完全相同，只有观测不同，适合做帧数扩展性实验。

> 说明：原方案写的是相机从 `(0,0,0)` 沿 x 移动 2 m。这里为产生可见性变化，默认改为
> `x ∈ [-4, 4]` 且相机朝 +z；需要回归原来的短轨迹/看向中心时用
> `--traj-length 2 --traj-center-x 1 --traj-mode lookat`。
> 需要直线轨迹时用 `--traj-z-sway 0`。

## 构建

```bash
mkdir -p build && cd build
cmake ..
make -j$(nproc)
```

## 生成数据

```bash
./build/generate_data --out data/dataset

# 自定义参数
./build/generate_data --frames 25 --points 150 --lines 40 \
    --noise 2.0 --seed 7 --out data/sweep/f25_n2

# 帧数扩展性扫描（同一 seed -> 同一场景）
for M in 4 8 16 25 50; do
  ./build/generate_data --frames $M --seed 42 --out data/sweep/f$M
done
```

完整选项见 `./build/generate_data --help`。

### 帧数扫描示例（默认场景，seed=42）

| 帧数 | 点观测 | 可用点(≥2) | 线观测 | 可用线(≥2) |
|---|---|---|---|---|
| 4 | 516 | 178 | 96 | 36 |
| 8 | 1151 | 200 | 223 | 50 |
| 16 | 2400 | 200 | 468 | 50 |
| 25 | 3799 | 200 | 752 | 50 |
| 50 | 7676 | 200 | 1526 | 50 |

注意：小帧数（如 M=4）时部分边缘特征只有 1 次观测。做帧数扩展性对比时，建议在求解器里
固定使用"最小帧数下仍可用"的特征子集，或明确报告每档 M 的有效特征数，避免特征集变化混淆结论。

## Step 1：BA 基线

```bash
./build/run_ba --joint --data data/dataset --out results/ba --max-iter 100
```

- 点/线 BA：g2o，**最小规范**（固定帧 0 + 首尾基线长度约束），Huber
- 线 BA 使用自定义 4D 线顶点 + 图像空间线残差
- `--joint` 额外运行点线联合 BA（共用同一个 g2o 图）
- 输出：`results/ba/{point_ba_poses, point_ba_points, line_ba_poses, line_ba_lines, point_line_ba_*, summary}.txt`
- 实现细节、与 `pose_only_sim` 的对照和自检结果见 [BA_STEP1_REPORT.md](BA_STEP1_REPORT.md)

## Step 2：三帧约束纯位姿

```bash
./build/run_pose_only --method original3frame --data data/dataset \
    --out results/pose_only/original3frame --max-iter 100
```

- 复用 `EdgeMultiFrameSE3ProjectPoint` 的三帧约束公式
- **B/F 逐点选择**：先收集每个点的所有观测帧，再从中选两个作为 B/F
  （默认最大视差，也支持 first/last），其余为 I
- 全局最小规范：固定帧 0 + 首尾基线尺度约束；逐点 B/F 不一定是这两帧
- 无 3D 点变量
- 实现细节与自检结果见 [POSE_ONLY_STEP2_REPORT.md](POSE_ONLY_STEP2_REPORT.md)

## Step 3：点不加权纯位姿

```bash
./build/run_pose_only --method point_unweighted --data data/dataset \
    --out results/pose_only/point_unweighted --max-iter 20
```

- 内层：全帧无加权全局 LS，O(M) 闭式
- 外层：像素等价角残差 `f·(d×(p*−c))/‖p*−c‖`
- 求解：自写交替 LM（每个外层迭代重新求 `p*`）
- 规范：固定帧 0 + 首尾长基线尺度约束（与 Step 2 相同的最小规范）
- 20 次迭代后继续优化会略微过拟合像素噪声；APEvs-GT 在 20 次附近最好
- 实现细节、自检和迭代数对比见 [POINT_LS_STEP3_REPORT.md](POINT_LS_STEP3_REPORT.md)

## Step 4：点加权纯位姿（PWMP）

```bash
./build/run_pose_only --method point_weighted --data data/dataset \
    --out results/pose_only/point_weighted --max-iter 20
```

- 内层：PWMP pairwise 闭式三角化 + CRLB 信息矩阵加权融合，O(M²)
- 外层：与 Step 3 相同的像素等价角残差 + 交替 LM + 最小规范
- 与 Step 3 的唯一区别是内层点求解：等权 LS vs 深度/协方差加权
- 结果、迭代数扫描和与不加权版本的对比见 [POINT_WEIGHTED_STEP4_REPORT.md](POINT_WEIGHTED_STEP4_REPORT.md)

## Step 5：线不加权纯位姿

```bash
./build/run_pose_only --method line_unweighted --data data/dataset \
    --out results/pose_only/line_unweighted --max-iter 20
```

- 内层：全帧两步闭式（`Σnnᵀ` 最小特征向量求方向 + 线性 LS 求位置）
- 外层：图像空间线残差（观测端点到预测线的像素距离）
- 交替 LM + 最小规范（固定帧 0 + 首尾基线尺度）
- 20 次迭代已收敛；线-only 约束较弱，但 50 帧下结果稳定
- 详见 [LINE_UNWEIGHTED_STEP5_REPORT.md](LINE_UNWEIGHTED_STEP5_REPORT.md)

## Step 6：线加权纯位姿（PWMP）

```bash
./build/run_pose_only --method line_weighted --data data/dataset \
    --out results/pose_only/line_weighted --max-iter 20
```

- 内层：两两平面求交 + 条件数/深度加权融合（方案中的方法）
- 外层：图像空间线残差 + 交替 LM + 最小规范
- 实测（S 形轨迹数据）：APE 0.0576 m、线方向 0.1152 rad、线垂距 0.2893 m，**明显差于不加权线方法**（0.0467 m / 0.0431 rad / 0.1237 m）
- 原因：标量权重无法刻画 4-DOF 线的不确定性；完整 4×4 协方差融合仍待推导
- 详见 [LINE_WEIGHTED_STEP6_REPORT.md](LINE_WEIGHTED_STEP6_REPORT.md)

## Step 7：点线融合

```bash
# 点线联合 BA（与点/线 BA 在同一次运行中输出）
./build/run_ba --joint --data data/dataset --out results/ba --max-iter 100

# 点线不加权纯位姿
./build/run_pose_only --method pointline_unweighted --data data/dataset \
    --out results/pose_only/pointline_unweighted --max-iter 20

# 点线加权纯位姿（点 PWMP + 线 pairwise 加权）
./build/run_pose_only --method pointline_weighted --data data/dataset \
    --out results/pose_only/pointline_weighted --max-iter 20
```

- 点、线残差直接求和，单位信息矩阵；纯位姿点/线 Huber δ = 3 px，BA 点边
  2.45 px、线边 3 px；第一版不加特征类型权重
- 纯位姿方法线性系统仍为 6(M−1)=294 维，特征每轮重新消元
- 实测：融合 BA 与点 BA 基本持平；融合不加权与点不加权基本持平；
  融合加权受线 pairwise 退化拖累
- 详见 [FUSION_STEP7_REPORT.md](FUSION_STEP7_REPORT.md)

## 结果对比框架

```bash
# 一键：构建 + 测试 + 已实现方法 + 对比
./scripts/run_all.sh

# 只对比已有结果
python3 scripts/compare_results.py --results results --out results/comparison
```

`compare_results.py` 自动扫描 `results/**/summary.txt`。对比表和图的排序按 Feature 分组：
**Initial → 所有点方法 → 所有线方法 → 所有融合方法**。支持两种格式：

- flat key-value（一个文件一个方法）
- `[section]` + key-value（一个文件多个方法，例如 BA 的 point/line/joint 三段）

输出：

| 文件 | 内容 |
|---|---|
| `comparison.csv` / `comparison.md` | 方法对比表（含初始位姿行） |
| `comparison_diagnostics.csv` | 诊断表：变量数/图维度/线性系统维度/雅可比调用 |
| `comparison_point.png` | 点方法单独一张：APE / free APE / 旋转 / 时间 / 点 RMSE / CE / 图维度 |
| `comparison_line.png` | 线方法单独一张：APE / free APE / 旋转 / 时间 / 线方向 / 线垂距 / CE / 图维度 |
| `comparison_fusion.png` | 融合方法单独一张：APE / free APE / 旋转 / 时间 / 点 RMSE / 线方向 / 线垂距 / 图维度 |
| `comparison_point_efficiency.png` | 点方法效率-精度散点（运行时间 vs free APE） |
| `comparison_line_efficiency.png` | 线方法效率-精度散点（运行时间 vs free APE） |
| `comparison_fusion_efficiency.png` | 融合方法效率-精度散点（运行时间 vs free APE） |

新方法只需要写 `summary.txt`，建议包含：

```text
method <显示名>
category <point_ba|line_ba|pose_point|pose_line|fusion>
ok 1
edges ...
iterations ...
time_ms ...
initial_chi2 ...
final_chi2 ...
num_vertices ...          # 图变量数
graph_dimension ...       # 图变量总维度（位姿 + 点/线）
linear_system_dim ...     # 实际求解的线性系统维度（扣除 fixed/marginalized）
num_fixed ...
num_marginalized ...
compute_error_calls ...   # 实际 Edge::computeError 调用次数
init_ape_aligned_rmse ...
init_free_ape_aligned_rmse ...
init_rot_mean_deg ...
ape_aligned_rmse ...
free_ape_aligned_rmse ...
rot_mean_deg ...
point_rmse_aligned ...      # 点方法
line_dir_mean_rad ...       # 线方法
line_dist_mean_m ...
```

## 测试

```bash
cd build && ctest --output-on-failure
# 或
./build/test_data_generator
./build/test_ba
./build/test_pose_only
```

测试覆盖：数量、零噪声投影一致性、线的归一化与端点一致性、**可见性随帧变化**、
**场景与帧数无关**、同种子可复现、不同种子有差异、像素/位姿噪声的均值与量级。

## 输出文件

| 文件 | 格式 | 说明 |
|---|---|---|
| `camera_intrinsics.txt` | `fx fy cx cy width height` | 内参 |
| `poses_gt.txt` | `frame_id R00 R01 R02 R10 ... R22 tx ty tz` | 真值位姿，`R_cw/t_cw` |
| `poses_init.txt` | 同上 | 带噪初始位姿 |
| `points_gt.txt` | `point_id x y z` | 3D 点真值 |
| `lines_gt.txt` | `line_id p0x p0y p0z p1x p1y p1z` | 3D 线段真值 |
| `point_observations.txt` | `frame_id point_id u v` | 带噪点观测 |
| `line_observations.txt` | `frame_id line_id a b c u0 v0 u1 v1` | 带噪图像直线（`a²+b²=1`）及形成它的带噪端点 |
| `metadata.txt` | `key value...` | 生成参数 |
| `summary.txt` | `key value` | 数量、观测统计、可用特征数（≥`min_observations`） |

## 检查生成的数据

```bash
python3 scripts/inspect_data.py --data data/dataset
python3 scripts/inspect_data.py --data data/dataset --plot   # 额外输出 scene.png
```

## 可复现性

相同 `seed` + 相同参数 → 逐位相同的数据文件。点、线、位姿噪声、点像素噪声、线像素噪声
分别使用独立的随机流，因此单独调整某一类参数不会扰动其他类别的数据。

## 已确认的实验设计约定（供后续求解器使用）

- **规范固定**：外层角残差目标对全局旋转/平移/尺度不变（7 维零空间）；固定第 0 帧位姿，
  并固定首两帧基线长度作为尺度约束，其余帧全部优化
- **统一最小规范**：所有方法固定帧 0 + 首尾长基线尺度约束；
  点/线 BA、三帧纯位姿、点不加权纯位姿都使用同一规范，便于横向对比
- 早期两锚帧（固定 0/M−1）的结果仅作为 legacy 参考，不再作为主结果
- **求解器**：第一版倾向自写 GN/LM（数值雅可比，天然含间接路径），g2o 集成后续再定

## 当前限制

- 尚未实现位姿估计、三角化与评估
- 线的噪声通过扰动投影像素端点生成，不是直接在 `(a,b,c)` 上加各向同性高斯
- 可见性只检查端点是否在图像内，未建模遮挡
- 线段两端点都可见才产生观测；无限直线交于图像但端点在外的情况会被丢弃
- 生成阶段不按可见性丢弃特征；小帧数下部分特征可能只有 0/1 次观测，需由求解器按 `min_observations` 筛选
