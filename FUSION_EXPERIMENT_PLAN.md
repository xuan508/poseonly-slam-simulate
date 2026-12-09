# 点线融合实验方案（Step 7）

> 状态：已于 2026-11-10 实现并完成默认 50 帧实验；结果见
> `FUSION_STEP7_REPORT.md`。现有 Step 1–6 的代码和结果保持不变。

## 1. 目标

在现有点-only / 线-only 方法基础上，增加点线联合优化，验证：

1. 点线联合约束是否比单一特征更准、更稳；
2. 纯位姿消元在融合场景下是否仍能保持速度优势；
3. 加权内层（点 PWMP + 线两两加权）在融合场景下是否仍然有效。

三种新方法：

- **Point-line BA**
- **Point-line unweighted pose-only**
- **Point-line weighted pose-only**

## 2. 方法定义

| 方法 | 优化变量 | 内层 | 外层残差 | 规范 |
|---|---|---|---|---|
| Point-line BA | 位姿 + 3D 点 + 3D 线 | 无 | 点重投影 + 图像空间线残差 | 最小规范 |
| Point-line unweighted | 只有位姿 | 点：全帧无加权 LS；线：全帧两步闭式 | 点角残差 + 图像空间线残差 | 最小规范 |
| Point-line weighted | 只有位姿 | 点：PWMP pairwise + CRLB；线：两两求交 + 条件数权重 | 同上 | 最小规范 |

三种方法使用同一份点+线数据、同一组 `poses_init`、同一最小规范，只改变「点/线是否作为变量」和「内层是否加权」。

## 3. 数学形式

### 3.1 点残差

BA 中使用重投影残差：

\[
r_i^p = \pi(R_i p_j + t_i) - u_{ij}\quad(2\text{ 维，像素})
\]

纯位姿中使用消元后的角残差：

\[
r_i^p = f\,\frac{d_i\times(p^*-c_i)}{\|p^*-c_i\|}\quad(3\text{ 维，像素等价})
\]

其中

\[
d_i=\mathrm{normalize}(R_i^T K^{-1}[u,v,1]^T),\qquad
c_i=-R_i^T t_i
\]

### 3.2 线残差

统一使用图像空间线残差：

```
m = q × d
d_c = R d
m_c = R m + t × d_c
l_pred ∝ K^{-T} m_c
r_i^l = [ l_pred·h(u0), l_pred·h(u1) ]   // 2 维，像素
```

其中 `h(u) = [u, v, 1]^T`，`u0,u1` 是带噪观测端点。

### 3.3 联合目标

\[
J=\sum_{\text{点观测}}\rho(\|r^p\|^2)
 +\sum_{\text{线观测}}\rho(\|r^l\|^2)
 +w_g\big(\|c_{M-1}-c_0\|-L_0\big)^2
\]

- 点、线残差都是像素量纲；
- 信息矩阵用单位阵；
- Huber：纯位姿点/线统一 δ = 3 px；BA 沿用 Step 1 的设置，点边
  δ = 2.45 px、线边 δ = 3 px；
- 没有点-线交叉项，融合就是联合残差求和。

**观测数不平衡**：默认数据约 7722 条点观测、1539 条线观测，点会主导代价。
第一版**不额外加特征类型权重**，保持方案的等权像素残差；后续可做归一化消融。

## 4. 规范与初值

### 4.1 最小规范

所有方法统一：

- 固定帧 0
- 首尾基线长度约束 `‖c_{M-1}−c_0‖ = L0`（L0 来自 `poses_init`）

### 4.2 初值

- 位姿：`poses_init`
- BA 的 3D 点：用 `poses_init` 全帧无加权 LS
- BA 的 3D 线：用 `poses_init` 全帧两步闭式
- 纯位姿：点/线在每个外层迭代重新消元

## 5. Point-line BA 图结构

同一个 g2o `SparseOptimizer` 中：

```
位姿顶点：VertexVIPose（固定帧 0）
点顶点：  VertexPointXYZ（marginalized）
线顶点：  VertexLine（4D，marginalized）
点边：    EdgeSE3ProjectPoint
线边：    EdgeLineProjection
尺度约束：EdgeScaleBaseline（帧 0 与 M−1）
求解：    BlockSolverX + LinearSolverEigen + Levenberg
```

诊断：

- `num_edges` = 点观测数 + 线观测数
- `num_vertices` = M + N_used + L_used
- `graph_dimension` = 6M + 3N_used + 4L_used
- `linear_system_dim` = 6(M−1)
- `CE calls` 同时包含点、线边

风险：`BlockSolverX` 同时处理 3D 点和 4D 线两类 marginalized 顶点，需要验证 Schur 补和数值稳定性。

## 6. Point-line 纯位姿求解

外层交替 LM，每轮：

1. 用当前位姿求所有点的 `p*` 和所有线的 `(d*, q*)`
2. 固定特征估计，累加点/线残差的 H、g
3. 按位姿帧块求解 6×6（加尺度约束行）
4. 接受/拒绝，重新求内层特征

内层组合：

| 版本 | 点内层 | 线内层 | 复杂度 |
|---|---|---|---|
| 不加权 | 全帧全局 LS（O(M)） | 全帧两步闭式（O(M)） | O((N+L)M) |
| 加权 | PWMP pairwise + CRLB（O(M²)） | 两两求交 + 条件数权重（O(M²)） | O((N+L)M²) |

外层特征不进入变量，线性系统维度仍为 6(M−1)。

## 7. 实验矩阵与公平性

默认数据：50 帧、200 点、50 线、1 px 像素噪声、1°/0.05 m 位姿噪声。

| 优化器类型 | 点-only | 线-only | 点+线融合 |
|---|---|---|---|
| BA | Point BA | Line BA | **Point-line BA** |
| 不加权纯位姿 | Point unweighted | Line unweighted | **Point-line unweighted** |
| 加权纯位姿 | Point weighted PWMP | Line weighted PWMP | **Point-line weighted** |

公平性：

- 同一份数据、同一 `poses_init`、同一最小规范；
- 同一特征筛选（≥2 次观测）；
- 同一 Huber 设置：纯位姿点/线 δ=3 px；BA 点边 2.45 px、线边 3 px
  （与 Step 1 各基线一致）；
- 纯位姿迭代 20 次，BA 迭代 100 次；
- 同一评估：APE、free APE、旋转、点 RMSE 对齐、线方向/垂距、时间、迭代、CE、图维度/线性系统维度。

可选消融（建议时间允许时做）：

- 点加权 + 线不加权
- 点不加权 + 线加权
- 点/线特征类型权重（按观测数归一化）

## 8. 实现步骤

| 阶段 | 内容 | 验收 |
|---|---|---|
| P0 | 共享点/线 track、残差、内层求解接口 | 现有 point-only/line-only 单测仍通过 |
| P1 | Point-line BA（g2o 组合图） | 零噪声 APE/点/线误差 < 1e-6；混合 marginalized 稳定 |
| P2 | Point-line unweighted pose-only | 零噪声恢复真值；默认噪声 chi2 下降、APE 改善 |
| P3 | Point-line weighted pose-only | 与不加权对比；如实报告线加权的影响 |
| P4 | 驱动 `run_ba --joint`、`run_pose_only --method pointline_*` | 结果写入 `results/` |
| P5 | 对比框架新增 Feature=`fusion` 及第三张图 | `comparison_fusion.png` / `comparison_fusion_efficiency.png` |
| P6 | Step 7 实验报告 | 精度/速度/消融结论 |

建议新增文件：

```
include/pwmp/pose_only_fusion.h
src/pose_only_fusion.cpp
src/ba_joint.cpp
```

驱动扩展：

```
./build/run_ba --joint --data data/dataset --out results/ba_joint
./build/run_pose_only --method pointline_unweighted ...
./build/run_pose_only --method pointline_weighted ...
```

## 9. 预期与风险

- **Point-line BA**：精度最好，但最慢；点/线联合约束对位姿更有帮助。
- **Point-line unweighted**：应比点-only/线-only 更稳，速度仍快，可能是综合最优候选。
- **Point-line weighted**：点 PWMP 有温和收益；但线 pairwise 加权在 Step 6 已证明不稳定，融合后可能被线拖累。需要如实报告，不为了结果好看而替换方案。
- **观测数不平衡**：点观测约为线的 5 倍，线的贡献可能被淹没；第一版保持等权，必要时再做特征类型权重消融。
- **混合 marginalized 顶点**：3D 点 + 4D 线同时 Schur 消元，需要验证数值稳定性。

## 10. 设计选择与实现状态（含原推荐）

实现状态（2026-11-10）：

- 采用推荐 1/3/4：点 PWMP + 线 pairwise 条件数权重；g2o 组合图；单独 fusion 对比图。
- 第一版不做特征类型权重（推荐 5）。
- 两项消融（推荐 2：点加权+线不加权、点不加权+线加权）尚未运行，列为后续。
- Point-line weighted 的线侧保持方案定义的标量条件数权重；实测线侧退化，
  如实报告见 `FUSION_STEP7_REPORT.md`。

1. **“点线加权”的内层定义**
   - 推荐：按方案 = 点 PWMP pairwise + 线 pairwise 条件数加权。
   - 备选：线侧改用不加权（因为 Step 6 已知不稳定）。

2. **是否增加两个消融**
   - 推荐：是，`点加权+线不加权`、`点不加权+线加权`，用于分离两者贡献。

3. **Point-line BA 实现**
   - 推荐：g2o 组合图（复用现有点/线顶点与边）。
   - 备选：自写联合 LM（工作量大，暂不需要）。

4. **对比图**
   - 推荐：新增第三组 Feature=`fusion`，单独出 `comparison_fusion.png` / `comparison_fusion_efficiency.png`，不混进点/线两张图。

5. **是否做特征类型权重**
   - 推荐：第一版不做，保持等权像素残差；后续把「按观测数归一化」作为消融。
