# Step 2：三帧约束纯位姿实现与自检报告

## 1. 实现内容

复现 `pose_only_sim/src/test_multiframe_edge.cpp` / `test_multiframe_edge_opt.cpp` optimizer1
的 `EdgeMultiFrameSE3ProjectPoint` 三帧约束，但 **B/F 改为逐点选择**：

- 对每个点先收集它的**所有观测帧**
- 从这些观测帧中选择两个作为 B/F，其余观测帧作为 I
  - 默认：选**视差最大**的一对（射线夹角最大）
  - 可选：first/last
  - 最小视差阈值：0.5°
- 每个 `(点, I)` 观测建一条三帧边
- 边公式与旧代码完全一致
- 点由 B/F 两条射线**隐式确定**，无 3D 点变量
- 全局规范：**最小规范**——固定帧 0 + 首尾基线长度约束；
  **逐点 B/F 不一定是这两帧**

核心公式：

```
X = ((u−cx)/fx, (v−cy)/fy, 1)

R_bf = R_f R_b^T,   t_bf = t_f − R_bf t_b
R_bi = R_i R_b^T,   t_bi = t_i − R_bi t_b

λ_bf = ‖t_bf × X_f‖
θ_bf = ‖X_f × R_bf X_b‖

P_pred = λ_bf · R_bi X_b + θ_bf · t_bi
uv_pred = 投影(P_pred)
e = uv_obs_I − uv_pred
```

## 2. 与旧工程 optimizer1 的差异

| 项 | 旧 optimizer1 | 本实现 |
|---|---|---|
| B/F | 全局固定 first / last | **逐点从观测帧中选**（默认最大视差） |
| 使用的观测 | 只保留同时被 first/last 看到的点 | 每个点的所有观测都参与（B/F/I） |
| 全局规范 | 固定 first/last | 固定帧 0 + 首尾基线尺度，与逐点 B/F 独立 |
| 边公式 | `EdgeMultiFrameSE3ProjectPoint` | 相同 |

旧做法在长轨迹上会丢掉大量首尾不共视的点；逐点选 B/F 后，默认 8 m 可见性数据也能使用。

## 3. 自检结果

### 3.1 零噪声

- 8 帧、80 点、默认 8 m forward 轨迹；像素/位姿噪声均为 0
- APE（对齐后）= 0
- 重建点 RMSE = 0
- chi2 = 0
- 帧 0 固定；首尾基线长度保持不变
- **全部通过**

### 3.2 位姿噪声 + 精确观测

- 20 帧、120 点，像素噪声 0，位姿噪声 1° / 0.05 m
- chi2 降低
- free-frame APE：**0.0767 → 0.0241 m**
- **通过**

### 3.3 20 帧带噪（默认 8 m forward）

- 像素 1 px、位姿 1° / 0.05 m
- 边数 1634
- chi2：358726 → 5750
- APE（对齐后）：0.0810 → 0.0256 m
- free-frame APE：0.0831 → **0.0231 m**
- 旋转误差：0.94° → 1.78°（小帧数下旋转被噪声主导）
- 75 次迭代 / 608 ms（最小规范下收敛更慢）
- **通过**

### 3.4 50 帧正式数据（`data/dataset`，默认 8 m forward）

| 指标 | 初始 | 结果 |
|---|---|---|
| 边数 | — | 7322 |
| chi2 | 1.555e6 | **2.428e4** |
| APE 对齐 (m) | 0.0907 | **0.0234** |
| free-frame APE (m) | 0.0913 | **0.0216** |
| 旋转误差 mean (°) | 0.750 | **0.602** |
| 重建点 RMSE 原始 / 对齐 (m) | — | 0.060 / **0.0220** |
| 时间 | — | 1446 ms |
| 迭代 | — | 36 |

**结论**：最小规范下 APE 从两锚帧版本的 0.0331 降到 **0.0234 m**，点重建对齐误差从 0.0369 降到 **0.0220 m**；
代价是迭代数从 22 增加到 36、时间从 716 ms 增加到 1446 ms——最小规范少了两个锚帧约束，收敛更慢。

## 4. 逐点 B/F 的选择

默认 `kMaxParallax`：

- 对每个点的所有观测，计算初始位姿下的世界射线方向
- 选择 `‖d_i × d_j‖` 最大的一对作为 B/F
- 其余观测作为 I
- 视差小于 `min_parallax_deg` 时跳过该点

也支持 `kFirstLast`（按帧号首尾），通过 `PoseOnlyOptions::base_selection` 切换。

## 5. 产物

- `results/pose_only/original3frame/poses_est.txt`
- `results/pose_only/original3frame/points_est.txt`（由各点 B/F 重建，仅用于评估）
- `results/pose_only/original3frame/summary.txt`

运行：

```bash
./build/run_pose_only --method original3frame --data data/dataset \
    --out results/pose_only/original3frame --max-iter 100
```

## 6. 注意事项

- 三帧边的 `keypoint_i_` 在旧代码中计算但未参与预测，本实现保持同样行为。
- 全局只固定帧 0，并用首尾长基线尺度约束固定规范；它们不一定参与每个点的 B/F。
- 重建点使用每个点自己的 B/F；8 m 基线下对齐后误差约 2.2 cm，原始误差包含全局偏移。
- 最小规范去掉了两个带噪锚帧，APE/点误差更好，但迭代数和运行时间增加；早期两锚帧结果仅作 legacy 参考。
- 小帧数（20）时旋转误差可能被噪声主导；50 帧更稳定。
