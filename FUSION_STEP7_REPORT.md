# Step 7：点线融合实验报告

## 1. 实现内容

按 `FUSION_EXPERIMENT_PLAN.md` 实现三种方法，点/线使用同一份数据、同一
`poses_init` 和同一最小规范：

| 方法 | 优化变量 | 点内层 | 线内层 | 驱动 |
|---|---|---|---|---|
| Point-line BA | 位姿 + 3D 点 + 3D 线 | g2o 重投影边 | g2o 图像空间线边 | `run_ba --joint` |
| Point-line unweighted | 只有位姿 | 全帧无加权 LS | 全帧两步闭式 | `run_pose_only --method pointline_unweighted` |
| Point-line weighted | 只有位姿 | PWMP pairwise + CRLB | 两两求交 + 条件数权重 | `run_pose_only --method pointline_weighted` |

- 点残差：纯位姿使用消元后的角残差 `f·d×(P−c)/‖P−c‖`；BA 使用重投影残差。
- 线残差：统一图像空间线残差，取带噪观测端点。
- 联合目标：点、线残差直接求和，单位信息矩阵；纯位姿点/线 Huber δ = 3 px，
  BA 点边沿用点 BA 的 δ = 2.45 px、线边 δ = 3 px；第一版不加特征类型权重。
- 规范：固定帧 0，首尾基线长度约束 `‖c_{M−1}−c_0‖ = L0`。
- 纯位姿外层线性系统始终为 6(M−1) = 294 维，特征在每个外层迭代重新消元。

新增/修改文件：

```
include/pwmp/pose_only_fusion.h
src/pose_only_fusion.cpp
src/ba_joint.cpp
src/run_ba.cpp              // --joint
src/run_pose_only.cpp       // pointline_unweighted / pointline_weighted
scripts/compare_results.py  // Feature=fusion 与第三张对比图
scripts/run_all.sh          // 跑全部融合方法
```

## 2. 自检

- 零噪声：三种方法 APE、点 RMSE、线方向/垂距均 < 1e-6；
  BA 与不加权纯位姿 chi2 < 1e-9，加权纯位姿 chi2 < 1e-5。
- 20 帧带噪：三种方法均可运行、chi2 下降、结果有限。
- 混合 marginalized 顶点（3D 点 + 4D 线）在 g2o 中联合 Schur 消元稳定。
- `ctest` 3/3 通过；现有 point-only / line-only 测试未回归。

## 3. 默认 50 帧结果

点观测 7722，线观测 1539；初始 APE 0.0907 m。BA 100 次、纯位姿 20 次迭代。

| 方法 | 边数 | 迭代 | 时间 (ms) | APE (m) | Free APE (m) | 旋转 (°) | 点 RMSE aligned (m) | 线方向 (rad) | 线垂距 (m) |
|---|---|---|---|---|---|---|---|---|---|
| Point BA | 7722 | 21 | 707 | 0.0216 | 0.0197 | 0.513 | 0.0083 | — | — |
| Point unweighted | 7722 | 20 | 234 | 0.0142 | 0.0102 | 0.241 | 0.0064 | — | — |
| Point weighted | 7722 | 20 | 611 | 0.0132 | 0.0089 | 0.278 | 0.0064 | — | — |
| Line BA | 1509 | 75 | 781 | 0.0516 | 0.0463 | 1.624 | — | 0.0367 | 0.1061 |
| Line unweighted | 1539 | 20 | 48 | 0.0313 | 0.0275 | 0.315 | — | 0.0352 | 0.0944 |
| Line weighted | 1539 | 20 | 123 | 0.0472 | 0.0456 | 0.665 | — | 0.0852 | 0.3178 |
| **Point-line BA** | 9231 | 52 | 1901 | 0.0214 | 0.0196 | 0.517 | 0.0090 | 0.0263 | 0.1016 |
| **Point-line unweighted** | 9261 | 20 | 281 | 0.0145 | 0.0104 | 0.236 | 0.0065 | 0.0314 | 0.0926 |
| **Point-line weighted** | 9261 | 20 | 745 | 0.0138 | 0.0090 | 0.317 | 0.0107 | 0.0869 | 0.2769 |

诊断：

| 方法 | 变量 | 图维度 | 线性系统 | 固定 | marginalized | CE calls |
|---|---|---|---|---|---|---|
| Point-line BA | 299 | 1096 | 294 | 1 | 249 | 9.999M |
| Point-line unweighted | 50 | 300 | 294 | 1 | 0 | 2.796M |
| Point-line weighted | 50 | 300 | 294 | 1 | 0 | 2.797M |

对比图：`results/comparison/comparison_fusion.png`、
`results/comparison/comparison_fusion_efficiency.png`。

## 4. 结果分析

### 4.1 Point-line BA

- 相对 Point BA：APE 0.0216 → 0.0214 m，基本持平；线方向/垂距误差
  0.0263 rad / 0.1016 m，优于 Line BA 的 0.0367 / 0.1061。
- 相对 Line BA：APE 0.0516 → 0.0214 m，提升明显，点观测主导了位姿精度。
- 代价：9.999M 次 computeError，约为 Point BA 的 3 倍；时间 1901 ms，
  是融合纯位姿的 6.8 倍。混合 3D 点 + 4D 线的 Schur 补数值稳定，没有出现
  求解失败。

### 4.2 Point-line unweighted

- 与 Point unweighted 基本持平：APE 0.0142 → 0.0145 m，Free APE
  0.0102 → 0.0104 m；旋转略好（0.241 → 0.236°）。
- 线估计与 Line unweighted 接近（方向 0.0352 → 0.0314 rad，垂距
  0.0944 → 0.0926 m）。
- 时间 281 ms，比 Point unweighted 慢约 20%，但线性系统维度不变（294），
  仍比 Point-line BA 快 6.8 倍。
- 结论：在当前数据上，融合没有带来明显的位姿精度增益。点观测约为线的
  5 倍，等权像素残差下位姿主要被点约束，这与方案第 9 节的预判一致。

### 4.3 Point-line weighted

- 融合加权相对融合不加权，APE 0.0145 → 0.0138 m，Free APE
  0.0104 → 0.0090 m；与 Point weighted 的 0.0132 / 0.0089 m 基本持平。
  注意该版本同时更换了点、线内层，单看总指标不能把收益单独归因于点 PWMP；
  方案中的两项消融（点加权+线不加权、点不加权+线加权）尚未运行。
- 线 pairwise 加权仍然拖累结果：线方向 0.0314 → 0.0869 rad，垂距
  0.0926 → 0.2769 m，旋转 0.236 → 0.317°；初始 chi2 也从 8.99e5 升到
  1.90e6。与 Step 6 的负面结果一致，说明问题在线侧标量权重，而不是融合
  框架。
- 时间 745 ms，是融合不加权的 2.7 倍。

## 5. 结论

1. **点线联合约束比线-only 更准**，但在点-only 已经很强的场景中，融合的
   精度增益有限；Point-line BA 与 Point BA 基本持平，Point-line unweighted
   与 Point unweighted 基本持平。
2. **纯位姿消元在融合场景下仍保持速度优势**：线性系统维度保持 294，不随
   特征数量增长；Point-line unweighted 比 Point-line BA 快 6.8 倍，
   computeError 调用少 3.6 倍。
3. **线加权仍是短板**：按方案实现的 pairwise 条件数标量权重在融合中继续
   退化，使旋转和线指标变差；融合加权相对不加权的 APE 改善不能单独归因于
   点 PWMP，需补做点/线消融才能分离贡献。线侧要改善需要 4×4 协方差/
   逆协方差融合。
4. 第一版按方案保持等权像素残差，没有做特征类型权重；点主导代价是当前
   融合增益有限的主要原因。

## 6. 后续工作

- 方案第 7 节的可选消融：`点加权+线不加权`、`点不加权+线加权`，用于分离
  点/线加权各自的贡献；
- 按观测数归一化的点/线特征类型权重；
- 线 pairwise 的 4×4 协方差融合，替代标量条件数权重；
- 如需要更大的融合增益，可调整场景使线观测占比更高或线的几何信息更显著。

## 7. 产物

- `results/ba/summary.txt`（`[point_line_ba]`）
- `results/pose_only/pointline_unweighted/`
- `results/pose_only/pointline_weighted/`
- `results/comparison/comparison.csv`
- `results/comparison/comparison_fusion.png`
- `results/comparison/comparison_fusion_efficiency.png`
