# pwmp_pose_only_sim 数据集说明

本文档描述 `data/dataset/`（默认 50 帧）与 `data/sweep/f{4,8,16,25,50}/` 下生成的数据。
所有统计数字对应默认参数（`seed=42`）。

## 1. 数据集定位

用于 PWMP 多视图闭式三角化 + 纯位姿优化的仿真实验，当前只包含**数据生成**，不含求解器。

- 3D 点：投影为 2D 像素观测
- 3D 线段：投影为 2D 图像直线
- 真值位姿 + 带噪初始位姿
- 真值 3D 点/线
- 可见性随帧变化，支持「可见性变化」和「帧数扩展性」实验

## 2. 坐标系与位姿约定

| 项 | 约定 |
|---|---|
| 世界系 | x 向右，y 向上，z 向前（场景深度） |
| 相机系 | 针孔模型，光轴 +z |
| 位姿 | `x_cam = R_cw * x_world + t_cw` |
| 光心 | `c_w = -R_cw^T * t_cw` |
| 投影 | `u = fx * X/Z + cx`，`v = fy * Y/Z + cy`，要求 `Z > 0` |
| 图像直线 | `l = (a,b,c)`，`a² + b² = 1`，`l^T[u,v,1]` 是有符号像素距离 |
| 3D 线段 | 两端点 `p0, p1`；方向 `d = normalize(p1-p0)`，Plücker 矩 `m = p0 × d` |

**注意**：本工程中 `v = fy*Y/Z + cy`，且 forward 模式下相机 +y 与世界 +y 同向（`R_cw = I`），
因此 **v 轴向上**，与 OpenCV 常用的「v 向下」相反。纯几何实验内部自洽；若要与 OpenCV 图像坐标对接，
需做 `v' = height - v` 或等价翻转。

## 3. 场景与轨迹

默认参数（见 `metadata.txt`）：

```text
seed 42
num_frames 50
num_points 200
num_lines 50
pixel_noise 1        # 每个像素坐标/线段端点的高斯噪声 σ=1 px
rot_noise_deg 1      # 初始位姿旋转噪声 σ=1°
trans_noise 0.05     # 初始位姿光心平移噪声 σ=0.05 m
min_observations 2   # 只用于统计“可用特征”，不过滤
min_line_pixel_length 20
box_min -2 -1 3
box_max  2  1 8
traj_center_x 0
traj_length 8
traj_y_sway 0.1
traj_z_sway 1
traj_mode forward
fx=500 fy=500 cx=320 cy=240 640x480
```

- **场景**：点与线段端点均匀分布在 `[-2,2] × [-1,1] × [3,8]` 的盒子内
- **轨迹**：50 帧沿 x 从 −4 到 +4（相邻帧间距 0.163–0.208 m），`y = 0.1·sin(πt)`，
  `z = 1.0·sin(2πt)`；x–z 平面内是一条 S 形曲线，不是直线
- **forward 模式**：相机始终朝世界 +z，不转向；轨迹两端靠近相机的点会落到视场外，产生可见性变化
- **lookat 模式**：`--traj-mode lookat --look-at 0 0 5.5`，相机始终看向目标点
- 需要回到直线轨迹时用 `--traj-z-sway 0`

**关键设计**：3D 场景只由 `seed` + `box` 决定，与 `num_frames` 无关。
同一 `seed` 生成不同帧数时，点和线的坐标完全相同，只有观测不同。

## 4. 观测生成与噪声模型

1. 用**真值位姿**把 3D 点投影到图像；若 `Z>0` 且像素在 `[0,640)×[0,480)` 内，则记录观测
2. 点观测：对 `u,v` 各加 `N(0, 1px)` 噪声
3. 线观测：投影两个端点，要求两端点都可见且**投影像素长度 ≥ 20 px**；
   对端点各加 `N(0,1px)` 噪声，由两个带噪端点求图像直线并归一化到 `a²+b²=1`；
   **带噪端点本身也会保存**，用于图像空间线残差
4. 初始位姿：真值位姿加旋转噪声（随机轴 + 高斯角度 σ=1°）和光心平移噪声（σ=0.05 m/轴）

> 线的噪声是通过端点像素噪声**间接**产生的，不是直接在 `(a,b,c)` 上加各向同性高斯。

## 5. 文件清单与逐列格式

| 文件 | 列格式 | 说明 |
|---|---|---|
| `camera_intrinsics.txt` | `fx fy cx cy width height` | `500 500 320 240 640 480` |
| `poses_gt.txt` | `frame_id R00..R22 tx ty tz` | 真值位姿，`R_cw/t_cw`，共 13 列 |
| `poses_init.txt` | 同上 | 带噪初始位姿，供优化器启动 |
| `points_gt.txt` | `point_id x y z` | 3D 点真值 |
| `lines_gt.txt` | `line_id p0x p0y p0z p1x p1y p1z` | 3D 线段两端点 |
| `point_observations.txt` | `frame_id point_id u v` | 带噪点观测 |
| `line_observations.txt` | `frame_id line_id a b c u0 v0 u1 v1` | 带噪图像直线（`a²+b²=1`）+ 带噪端点；`l` 由两端点归一化叉乘得到 |
| `metadata.txt` | `key value...` | 生成参数 |
| `summary.txt` | `key value` | 数量、观测统计、可用特征数 |

示例：

```text
# poses_gt.txt 第 0 行
0 1 0 0 0 1 0 0 0 1 4 0 0
# R_cw = I, t_cw = (4,0,0) -> 光心 c = (-4,0,0)

# points_gt.txt 第 0 行
0 -1.00567598233 -0.816351001433 6.73984300018

# point_observations.txt 第 0 行
0 0 541.794407538 180.145369625
# 帧 0，点 0，带噪像素 (u,v)

# line_observations.txt 第 0 行
0 3 0.758275305486 0.651934476071 -574.469708563 530.800041948 263.795137265 595.294177762 188.780987329
# 帧 0，线 3，图像直线 (a,b,c)，带噪端点 (u0,v0) (u1,v1)
# a²+b²≈1，c 是像素量级，正常
```

观测文件是**按帧主序**排列的（先帧 0 的所有点/线，再帧 1……），
但通过 `frame_id/point_id/line_id` 可任意索引。

## 6. 默认 50 帧数据集的统计

### 可见性

| 指标 | 数值 |
|---|---|
| 点观测总数 | 7676 / (50×200) = **76.8%** |
| 每点观测数 | min 23，median 38，mean 38.4，max 50 |
| 线观测总数 | 1526 / (50×50) = **61.0%** |
| 每线观测数 | min 16，median 30，mean 30.5，max 48 |
| 单帧点观测数 | min 68，mean 154，max 200（首帧 83，中间 200，末帧 68） |
| 单帧线观测数 | min 4，mean 31，max 50 |

每点观测数分布：

| 观测数区间 | 点数 |
|---|---|
| 21–30 | 43 |
| 31–40 | 73 |
| 41–50 | 84 |

每线观测数分布：11–20 有 3 条，21–30 有 25 条，31–40 有 17 条，41–50 有 5 条。

**深度与可见性的关系**：

| 点深度 z | 点数 | 平均观测数 | min / max |
|---|---|---|---|
| [3,4) | 42 | 26.8 | 23 / 33 |
| [4,5) | 42 | 34.5 | 29 / 41 |
| [5,6) | 29 | 40.2 | 31 / 46 |
| [6,7) | 45 | 43.0 | 35 / 50 |
| [7,8) | 42 | 47.5 | 37 / 50 |

近处点只在相机经过时进入视场，远处点在轨迹全程都基本可见。
做可见性/深度相关实验时要注意这个相关性。

### 几何与噪声

| 指标 | 数值 |
|---|---|
| 相机中心范围 | x ∈ [−4, 4]，y ∈ [0, 0.1]，z ∈ [−1, 1] |
| 相邻帧间距 | min 0.163，mean 0.186，max 0.208 m（曲线两端更快） |
| 线段投影像素长度 | min 20，mean 145，max 446 px（加噪前过滤；存储端点加噪后最小 19.2） |
| 初始位姿平移误差 | min 0.032，mean 0.087，max 0.165 m |
| 初始位姿旋转误差 | min 0.03，mean 0.75，max 2.20° |

### 帧数扫描数据集（同一 seed，同一场景）

| 帧数 | 点观测 | 可用点(≥2) | 线观测 | 可用线(≥2) |
|---|---|---|---|---|
| 4 | 516 | 178 | 96 | 36 |
| 8 | 1151 | 200 | 223 | 50 |
| 16 | 2400 | 200 | 468 | 50 |
| 25 | 3799 | 200 | 752 | 50 |
| 50 | 7676 | 200 | 1526 | 50 |

小帧数下边缘特征会掉到 1 次观测。做帧数扩展性对比时，建议固定使用「最小帧数下仍可用」的特征子集，
或每档明确报告有效特征数。

## 7. 如何读取

Python 示例：

```python
import numpy as np

K = np.loadtxt("data/dataset/camera_intrinsics.txt")
poses = np.atleast_2d(np.loadtxt("data/dataset/poses_gt.txt"))
points = np.atleast_2d(np.loadtxt("data/dataset/points_gt.txt"))
lines = np.atleast_2d(np.loadtxt("data/dataset/lines_gt.txt"))
pobs = np.atleast_2d(np.loadtxt("data/dataset/point_observations.txt"))
lobs = np.atleast_2d(np.loadtxt("data/dataset/line_observations.txt"))

# 位姿：R_cw/t_cw -> 光心 c_w
row = poses[0]
R_cw = row[1:10].reshape(3, 3)
t_cw = row[10:13]
c_w = -R_cw.T @ t_cw

# 点观测：帧 0，点 0
f, pid, u, v = pobs[0]

# 线观测：a,b,c 是图像直线；u0,v0,u1,v1 是形成该直线的带噪端点
f, lid, a, b, c, u0, v0, u1, v1 = lobs[0]
dist = a * u + b * v + c          # l^T [u,v,1]：有符号像素距离

# 3D 线的 Plücker 表示
p0, p1 = lines[0, 1:4], lines[0, 4:7]
d = (p1 - p0) / np.linalg.norm(p1 - p0)
m = np.cross(p0, d)
```

C++ 侧对应结构体在 `include/pwmp/types.h`，读取逻辑可参考 `src/data_generator.cpp` 的 `save()`。

## 8. 真实走廊模式（`--scene room --traj-mode corridor`）

这是目前的主数据集 D0，用于替代旧的 box/sweep 设置：

- **场景**：3.0 m × 2.6 m × 12 m 的封闭走廊，相机在内部从 z=0 前进到 z=8；
  点采样在左/右墙、地板、天花板、尽头墙的表面上；线也在表面上，
  ~2/3 为沿墙边/面内轴方向的结构线，~1/3 为面内随机方向的杂乱线；
- **轨迹**：沿 +z 前进，横向摆动 ±0.3 m、纵向 ±0.1 m，叠加 yaw ±4°、pitch ±2°、roll ±1°；
- **遮挡**：走廊内默认放 2 根立柱（`--obstacles 2`），点和线的可见性通过射线与墙面/立柱求交判断；
- **线部分可见**：先沿线采样求最长可见段，再投影、裁剪到图像边界；被遮挡或因边界裁剪的线会记录在
  `line_partial_observations`；
- **特征只保留可见帧数 ≥ `min_observations` 的候选**，因此 D0 中所有点/线至少有 3 个观测。

D0 生成命令（包含 Phase 2 观测层真实化）：

```bash
./build/generate_data --scene room --traj-mode corridor --out data/d0 \
  --frames 50 --points 150 --lines 50 \
  --corridor-width 3.0 --corridor-height 2.6 --corridor-length 12 \
  --corridor-sway-x 0.3 --corridor-sway-y 0.1 \
  --yaw-amp 4 --pitch-amp 2 --roll-amp 1 --obstacles 2 \
  --line-length-min 0.3 --line-length-max 1.5 --line-clutter-ratio 0.3 \
  --point-noise 1.0 --line-noise 1.0 \
  --line-perp-noise 0.7 --line-along-noise 2.0 \
  --point-outlier-ratio 0.02 --line-outlier-ratio 0.02 \
  --point-outlier-px 25 --line-outlier-px 25 \
  --point-track-loss 0.03 --point-track-recover 0.15 \
  --line-track-loss 0.02 --line-track-recover 0.15 \
  --texture-blank-regions 6 --texture-blank-reject 0.9 \
  --noise 1.0 --min-obs 3 --seed 42
```

其中：

- **外点**：2% 的点/线观测注入大误差（点按 25 px 高斯扰动，线整体平移 25 px），记录在 `outliers.txt`；
- **轨迹丢失**：可见帧上按两状态 Markov 过程丢失/恢复，产生成片缺口，而不是独立随机丢帧；
- **线端点噪声**：整条线共同法向偏移 σ=0.7 px，端点沿线独立滑动 σ=2 px；
- **局部低纹理**：6 个表面矩形内以 0.9 的概率拒绝点采样，形成局部稀疏区。

如果只想要 Phase 1 的几何基线，把上述外点比例、轨迹丢失、低纹理数量设为 0，
并把 `--line-perp-noise/--line-along-noise` 去掉即可。

D0 实测统计（seed 42）：

| 指标 | 数值 |
|---|---|
| 点 / 线 | 150 / 50 |
| 点观测 / 线观测 | 3685 / 1272 |
| 每点观测 / 每线观测 | 2–50（中位 25）/ 3–50（中位 24） |
| 每帧可见点 / 线 | 31–123（中位 78）/ 16–34（中位 25） |
| 点轨迹最大视角差 | p5 4.4° / 中位 15.3° / max 26.4° |
| GT 帧间旋转 | 均值 0.47° / max 0.69° |
| 点深度 | p5 3.2 / 中位 5.1 / p95 8.0 m |
| 线 3D 长度 | p5 0.40 / 中位 0.89 / p95 1.39 m |
| 线投影像素长度 | p5 22.6 / 中位 58.4 / p95 146.4 px |
| 遮挡拒绝（点观测 / 线帧） | 530 / 112 |
| 部分可见线观测 | 196 |
| 点外点 / 线外点 | 69 / 15 |
| 低纹理矩形 / 拒绝采样 | 6 / 22 |
| 结构线 : 杂乱线 | 33 : 17 |
| 点像素残差 | 中位 1.22 px / p90 2.28 px（p99 26 px 为外点） |
| 线端点到 GT 直线距离 | 中位 0.48 px / p90 1.15 px（p99 10.5 px 为外点） |

## 9. 适用实验与注意事项

**可以直接做的实验**

- 可见性变化：统计每点/每线观测数随深度、横向位置、帧号的变化；
  用 `--box-min/max`、`--traj-length`、`--fx/--fy` 调整视场
- 帧数扩展性：同一 `seed`，改 `--frames`，场景不变
- 噪声敏感性：改 `--noise`、`--rot-noise`、`--trans-noise`
- 点 vs 线：两个观测文件独立生成，噪声流也独立
- 点侧退化预设：在 D0 命令上改 `--points 60 --point-obs-keep 0.6`（低纹理），
  再加 `--point-noise 1.5`（点偏噪）

**需要注意**

1. `v` 轴向上，不是 OpenCV 的下向 v
2. 旧的 box/corridor 模式没有遮挡模型，可见性只看图像边界和 `Z>0`；
   room 模式才有射线遮挡
3. 旧模式要求线段**两端点都在图像内**；room 模式改为可见段裁剪，允许部分可见线
4. 旧模式生成阶段不按观测数过滤特征；room 模式会过滤，保证每点/线至少 `min_observations` 个可见帧
   （若再设置 `--point-obs-keep`，丢弃后可能低于该值）
5. forward 模式下真值旋转全是单位阵；room/corridor 模式有真实 yaw/pitch/roll
6. `min_observations` 在 room 模式下同时用于候选过滤和统计

## 10. 复现

```bash
cd /home/xuan/workspace/src/pwmp_pose_only_sim

# 默认 50 帧（旧 box/sweep 数据）
./build/generate_data --out data/dataset

# 帧数扫描
for M in 4 8 16 25 50; do
  ./build/generate_data --frames $M --seed 42 --out data/sweep/f$M
done

# D0 走廊数据集（Phase 2：外点 + 轨迹丢失 + 各向异性线噪声 + 低纹理）
./build/generate_data --scene room --traj-mode corridor --out data/d0 \
  --frames 50 --points 150 --lines 50 \
  --corridor-width 3.0 --corridor-height 2.6 --corridor-length 12 \
  --corridor-sway-x 0.3 --corridor-sway-y 0.1 \
  --yaw-amp 4 --pitch-amp 2 --roll-amp 1 --obstacles 2 \
  --line-length-min 0.3 --line-length-max 1.5 --line-clutter-ratio 0.3 \
  --point-noise 1.0 --line-noise 1.0 \
  --line-perp-noise 0.7 --line-along-noise 2.0 \
  --point-outlier-ratio 0.02 --line-outlier-ratio 0.02 \
  --point-outlier-px 25 --line-outlier-px 25 \
  --point-track-loss 0.03 --point-track-recover 0.15 \
  --line-track-loss 0.02 --line-track-recover 0.15 \
  --texture-blank-regions 6 --texture-blank-reject 0.9 \
  --noise 1.0 --min-obs 3 --seed 42

# 查看统计/3D 预览
python3 scripts/inspect_data.py --data data/dataset --plot

# D0 可视化（3D 场景、俯视/侧视、逐帧观测、轨迹时间线）
python3 scripts/visualize_dataset.py --data data/d0
```

同一 `seed` + 同一参数生成的文件逐字节相同（已用 `cmp` 验证）。
