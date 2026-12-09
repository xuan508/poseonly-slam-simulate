# PWMP 纯位姿求解器技术方案

本文档是求解器的早期设计稿，部分选择在实现阶段已调整；当前实际实现与结果以
`README.md`、各 `*_STEP*_REPORT.md` 和代码为准。主要差异：BA 使用 g2o，纯位姿
使用自写交替 LM；规范为固定帧 0 + 首尾基线长度约束；线加权第一版实现了标量
条件数/深度权重，完整 4×4 协方差尚未实现。
方案遵循的约定：

- 规范固定：固定第 0 帧位姿 + 首尾基线长度约束
- Baseline：原始三帧约束使用逐点 B/F；纯位姿每轮用当前位姿重新三角化
- 后端：BA 用 g2o，纯位姿用自写交替 LM
- 线方法：不加权两步闭式已实现；加权线第一版用标量权重，完整 4×4 协方差待推导

## 0. 结论摘要

| 项目 | 选择 |
|---|---|
| 后端 | BA：g2o（Schur + 稀疏）；纯位姿：自写 LM/GN，稠密 Eigen 线性代数 |
| 雅可比 | BA 由 g2o 计算；纯位姿外层数值差分，内层交替直接路径 |
| 点内层 | 不加权全局 LS；PWMP pairwise + CRLB 信息融合（加权 LS/IRLS 未采用） |
| 线内层 | 不加权两步闭式（SVD + 线性 LS）；加权版为 pairwise 求交 + 标量条件数/深度权重 |
| 规范 | 固定帧 0；`‖c_{M-1}−c_0‖ = L0`（L0 取初始长基线） |
| 点残差 | 像素等价的三维垂直残差 |
| 线残差 | 严格图像空间残差（观测端点到预测线的像素距离） |
| Baseline | 原始三帧约束：逐点选 B/F，不显式存 3D 点 |

## 1. 问题定义

### 1.1 符号

- 相机 `i` 的位姿：`x_cam = R_i x_world + t_i`，其中 `R_i = R_cw`，`t_i = t_cw`
- 光心：`c_i = -R_i^T t_i`
- 像素 `u_i = (u,v)`，归一化射线：`m_i = K^{-1}[u,v,1]^T`
- 世界系射线方向：`d_i = normalize(R_i^T m_i)`
- 3D 点：`p ∈ R^3`
- 3D 线：Plücker 表示 `(d, m)`，`d` 为单位方向，`m = q × d`（`q` 为线上任一点）
  - 最近点：`q0 = d × m`
  - 点 `q0` 到相机的深度尺度：`λ_i = ‖q0 - c_i‖`

### 1.2 变量与消元

- 外层变量：M 个位姿，每个 6 DOF
- 内层变量：每个特征的 3D 点 `p` 或 3D 线 `(d,m)`，**不进外层变量**
- 每个特征在每个观测帧产生残差；特征连接所有观测帧
- 消元后线性系统维数为 `6(M−1)`；M=50 时为 294（实测），稠密求解即可

### 1.3 外层目标

对点特征 `f`（观测帧集合 `S_f`）：

```
J_f(ξ) = Σ_{i∈S_f} ρ( ‖r_i^pt(ξ, p*(ξ))‖² )
```

对线特征：

```
J_f(ξ) = Σ_{i∈S_f} ρ( ‖r_i^ln(ξ, d*(ξ), m*(ξ))‖² )
```

其中 `ρ` 为 Huber，第一版可以不加。`p*`、`(d*,m*)` 是内层闭式解。

## 2. 内层特征估计

### 2.1 点：无加权全局最小二乘（方法 2）

目标：

```
min_p Σ_i ‖d_i × (p − c_i)‖²
```

这是关于 `p` 的线性最小二乘：

```
A = Σ_i (I − d_i d_i^T)
b = Σ_i (I − d_i d_i^T) c_i
A p = b
```

- 3×3 线性系统，`LDLT` 求解
- 复杂度 O(M)
- 退化保护：`A + εI`；若最小特征值过小，标记该特征不可用

### 2.2 点：加权全局最小二乘（方法 1 的可微版本）

目标：

```
min_p Σ_i w_i ‖d_i × (p − c_i)‖²,   w_i = 1 / λ_i²
```

`λ_i = ‖p − c_i‖` 依赖 `p`，用 IRLS：

1. 用上一轮 `p` 计算 `λ_i`、`w_i`
2. 解同上加权线性系统：
   ```
   A = Σ_i w_i (I − d_i d_i^T)
   b = Σ_i w_i (I − d_i d_i^T) c_i
   ```
3. 重复 2–3 次，或直到 `p` 变化小于阈值

- 复杂度 O(M)（固定迭代次数）
- 权重冻结后，`p*` 是位姿的线性函数，便于 Stage B 隐式微分

### 2.3 点：PWMP pairwise 融合（方法 1 的论文版本）

对每对 `(i,j)`：

```
v_ij = normalize((c_i − c_j) × (d_i + d_j))
d_ir = d_i − (v_ij·d_i) v_ij
d_jr = d_j − (v_ij·d_j) v_ij
λ_i  = ‖d_jr × (c_i − c_j)‖ / ‖d_ir × d_jr‖
p_ij = c_i + λ_i d_ir
```

协方差（CRLB 形式）：

```
C_ij = σ² [ (1/λ_i²)(I − d_i d_i^T) + (1/λ_j²)(I − d_j d_j^T) ]^{-1}
```

融合：

```
p* = (Σ_{i<j} C_ij^{-1})^{-1} Σ_{i<j} C_ij^{-1} p_ij
```

实现注意：

- 跳过 `‖d_ir × d_jr‖` 过小（视差不足）或深度为负的 pair
- `C_ij` 加 `εI` 正则化，避免奇异
- `σ` 统一取角度噪声（仿真中 `σ_θ ≈ σ_px / f`），只影响权重
- `C_ij` 是两射线 CRLB，不是 PWMP pair 解的真实协方差；作为融合权重使用
- 复杂度 O(M²)，M=50 时每特征 1225 对；配合交替策略可接受

**实现策略**：方法 1 同时实现 2.2（可微、O(M)）和 2.3（论文版本、O(M²)）。
求解器主路径用 2.2，2.3 作为精度/效率对照。

### 2.4 线：不加权两步闭式（方法 3）

图像直线 `l_i` 归一化为 `a²+b²=1`。反投影平面法向：

```
n_i = normalize(R_i^T K^T l_i)
```

平面过光心：`n_i^T (x − c_i) = 0`。

**Step 1：方向**（SVD）

```
min_d Σ_i (n_i^T d)²,  s.t. ‖d‖=1
```

解：`Σ_i n_i n_i^T` 最小特征值对应的特征向量。

**Step 2：位置**（线性 LS）

```
min_m Σ_i (m^T (n_i × d) − n_i^T c_i)²
A m = b,  A 的行 = (n_i × d)^T,  b_i = n_i^T c_i
```

**Step 3：Plücker 投影**

```
m ← m − (d^T m) d
```

退化保护：

- 最小/次小特征值比值过小 → 方向不稳定，标记不可用
- pair 的两平面接近平行时跳过
- `‖d‖`、`m` 每次求解后重新归一化/投影

### 2.5 线：加权 pairwise（方法 4，延后）

两平面求交的线：

```
d_ij = normalize(n_i × n_j)
```

取线上一点 `q`，满足两平面约束且到原点最近：

```
N = [n_i; n_j],  b = [n_i·c_i; n_j·c_j]
q = N^T (N N^T)^{-1} b
m_ij = q × d_ij
```

协方差框架未定。第一版先用标量条件数/深度权重实现方法 4；后续可用：

- 平面法向噪声的一阶传播，得到线的 4×4 信息矩阵
- 或按视差/条件数给一个简化权重，先验证趋势

## 3. 外层位姿优化

### 3.1 残差定义

**点残差**（3 维，像素等价）：

```
r_i^pt = f · (d_i × (p* − c_i)) / max(‖p* − c_i‖, ε)
```

- `‖r_i^pt‖ ≈ f · sin δθ ≈ f · δθ`，与像素噪声同量纲
- 残差天然垂直于 `d_i`，秩为 2；直接用 3 维残差 + 单位信息矩阵即可
- `δθ` 只在评估时用 `asin` 计算

**线残差**（2 维，严格图像空间，单位像素）：

1. 在估计的 3D 线 `(d*, m*)` 上取两点：
   ```
   q0 = d* × m*          // 最近点
   q1 = q0 + d*
   ```
   （也可以用 Plücker 直线投影公式，两者等价；取两点更直观）
2. 用位姿 `i` 投影：
   ```
   x_k = R_i q_k + t_i
   uv_k = (fx x/z + cx, fy y/z + cy),  要求 z > 0
   ```
3. 预测图像直线：
   ```
   l_pred = normalize((uv0,1) × (uv1,1)),  满足 a² + b² = 1
   ```
4. 与观测端点比较，得到两个有符号像素距离：
   ```
   r_k = l_pred^T (uv_obs_k, 1) / sqrt(a_pred² + b_pred²),  k = 0, 1
   ```
5. 符号对齐：若 `l_pred^T l_obs < 0`，先翻转 `l_pred`，避免残差符号跳变
6. 残差向量：
   ```
   r_i^ln = [r_0, r_1]   // 像素
   ```

说明：

- `uv_obs_0, uv_obs_1` 是 `line_observations.txt` 里保存的**带噪观测端点**（数据格式已增加这两列）
- 内层线求解仍然用 `l_obs` 反投影出的平面；外层残差用预测直线与观测端点，二者是不同环节
- 这是严格图像空间残差，直接对应生成时的 1 px 端点噪声，和点残差同为像素量纲
- 退化保护：两个投影点任一的 `z<=0` 时跳过该观测；投影线段过短时预测直线病态，可换用深度自适应的 `q1` 或标记该观测不可用

**鲁棒核**：

- 对二维/三维残差范数用 Huber
- 阈值 `δ = k · σ_px`，`k≈3`；第一版可以不加，先看高斯噪声下的表现

### 3.2 规范固定

点/线的归一化角残差对全局旋转、平移、尺度不变，零空间 7 维：

- 全局旋转 3 + 平移 3 + 尺度 1

约束：

1. 固定第 0 帧位姿（6 DOF），固定在**带噪初始位姿**
2. 尺度约束（1 DOF）：

```
r_g = w_g · ( ‖c_{M-1} − c_0‖ − L0 )
```

- `L0` 取**初始位姿**的首尾基线长度，不用真值
- 不要用相邻首两帧基线：默认数据相邻间距约 0.163 m，而平移噪声 0.05 m/轴，
  尺度误差可能到 ~40%；首尾基线 8 m，噪声约 0.9%
- `w_g` 取较大（如 1e4–1e6），等效硬约束；最终检查基线误差
- 该约束只增加一行，不增加变量

早期 Baseline 设计曾考虑固定两个锚帧（0 与 M/2）；实际实现未采用，统一使用
固定帧 0 + 首尾基线长度约束。

### 3.3 位姿参数化与更新

状态用 `(R_i, c_i)`（旋转 + 世界光心），增量 `δξ_i = (δθ_i, δc_i)`：

```
R_i' = Exp(δθ_i) · R_i
c_i' = c_i + δc_i
t_i' = −R_i' c_i'
```

选择理由：

- 光心直接参与点/线残差和尺度约束，`∂c/∂δc = I`
- 旋转扰动在相机系，`Exp` 用 Eigen `AngleAxisd`
- 第 0 帧不参与优化

直接雅可比第一版用**数值差分**（对 6 维增量，固定 `p*`，只重算残差，不重解内层），
代价很低；Stage B 再补解析式或保留数值。

### 3.4 LM 算法

每次迭代：

1. 对所有特征，用当前位姿求内层 `p*` / `(d*,m*)`
2. 计算所有残差块、直接雅可比（Stage A）或完整雅可比（Stage B）
3. 组装 `H = Σ J^T W J`、`g = Σ J^T W r`（含 Huber 权重、尺度约束行）
4. LM 阻尼：`(H + λ·diag(H)) Δ = −g`
5. 更新位姿，计算新代价：
   - 代价下降：接受，`λ ← max(λ/10, λ_min)`
   - 代价上升：拒绝，`λ ← λ×10`
6. 收敛判据（任一满足）：
   - 相对代价变化 `< 1e-6`
   - `‖g‖∞ < 1e-6`
   - 达到最大迭代（默认 50）
   - 步长 `‖Δ‖ < 1e-8`

**交替模式**（Stage A）的循环：

```
repeat:
  用当前位姿求所有特征的内层解
  repeat (若干次 LM 步，p*/线固定):
    组装残差/雅可比，解 LM，更新位姿
  until 位姿变化 < ε
until 相对代价变化 < δ
```

### 3.5 线性系统规模

- M=50：自由位姿 49×6 = 294，加 1 行尺度约束
- H 稠密（Stage B）或按帧块对角 + 尺度耦合（Stage A）
- 用 `Eigen::MatrixXd` + `LDLT` 即可；不需要稀疏求解器
- 主要成本在特征残差/雅可比与内层解，不在线性代数

## 4. 雅可比策略

### 4.1 Stage A：交替最小化（直接路径）

- 内层解一次，外层优化时把 `p*`、`(d*,m*)` 当常数
- 点残差只依赖本帧位姿；线残差只依赖本帧位姿
- H 按帧块对角（6×6），加尺度约束的少量耦合
- 优点：实现最简单、最快；先跑通正确性
- 缺点：外层不是完整 GN，线性收敛，迭代次数偏多

### 4.2 Stage B：隐式微分（完整 VarPro）

内层最优性条件记为 `g(p, ξ) = 0`（3 维）。对位姿求导：

```
(∂g/∂p) dp + (∂g/∂ξ) dξ = 0
dp/dξ = −(∂g/∂p)^{-1} (∂g/∂ξ)
```

残差总导数：

```
dr/dξ = ∂r/∂ξ|_p + (∂r/∂p) · (dp/dξ)
```

实现：

- 对**加权线性 LS 内层**（2.2），`A(ξ)p = b(ξ)`，可直接求 `dA/dξ`、`db/dξ`：
  ```
  dp = A^{-1} (db − dA·p)
  ```
  每个观测帧 6 个参数，O(M) 次 3×3 解，不需要重解内层
- 对**PWMP pairwise 内层**（2.3），融合公式含范数/叉乘，解析求导较繁；
  第一版不强行做 Stage B，保留 Stage A 或改用加权 LS 路径做 Stage B
- 间接项会带来跨帧耦合，H 变稠密；线性系统仍只有 ~300 维
- 收敛应为二次；用 Stage C 校验雅可比

### 4.3 Stage C：数值全微分（只做校验）

- 对每个位姿的 6 维增量做中心差分，每次重新求内层 `p*`
- 最稳但最慢；只在 M=6 的小规模、随机位姿上校验 Stage A/B 的雅可比
- 校验指标：`‖J_analytic − J_numeric‖ / ‖J_numeric‖ < 1e-5`

### 4.4 成本对比（估算）

M=50、N=200、每特征观测约 39 帧：

| 策略 | 每特征每迭代内层求解次数 | 复杂度 | 评价 |
|---|---|---|---|
| 交替 + LS 内层 | 1 | O(M) | 最快 |
| 交替 + PWMP 内层 | 1 | O(M²) | 可接受 |
| 隐式微分 + LS 内层 | 1 + O(M) 个 3×3 解 | O(M) | 快，推荐最终版 |
| 数值全微分 + PWMP | 2×6×M ≈ 600 | O(M³) | 只用于小规模校验 |
| g2o 默认数值差分 | 同上 | O(M³) | M=50 蒙特卡洛不可接受 |

## 5. Baseline 方法（早期设计，未采用）

> 实际实现的 Baseline 为原始三帧约束（逐点 B/F）与全帧纯位姿方法，没有使用
> “固定 0 与 M/2 两锚帧后冻结特征”的方案。以下仅保留设计记录。

- 锚帧：`0` 与 `M/2`，固定在带噪初始位姿
- 用两锚帧三角化每个点/线，之后**冻结**
  - 点：两视图线性 LS 或 PWMP 双视图
  - 线：两平面求交
- 只优化非锚帧位姿，残差同第 3.1 节
- 锚帧残差单独统计（它们不参与目标，因为点和锚帧都固定）
- 优势：规范由两个锚帧固定；实现简单
- 注意：baseline 与 PWMP 的自由度不同，评估时要明确口径

## 6. 评估设计

### 6.1 指标

| 指标 | 说明 |
|---|---|
| APE RMSE | SE(3) 对齐后位置误差；主表用 `scale=False`（规范已固定），附 `scale=True` |
| 旋转误差 | 测地线角度，度 |
| 点重建误差 | 估计点与真值点的欧氏距离 |
| 线重建误差 | 方向夹角；点到估计线的垂距 |
| 运行时间 | 单次求解，重复多次取中位数 |
| 迭代次数 | LM/交替收敛所需次数 |
| 残差统计 | 每特征/每帧残差、Huber 外点比例 |

### 6.2 验证顺序

1. **零噪声**：`pixel_noise=0, rot_noise=0, trans_noise=0`
   - 内层 `p*` 等于真值点（误差 < 1e-9）
   - 优化后 APE（对齐后）< 1e-6
   - 残差接近 0
2. **雅可比校验**：M=6，随机位姿，Stage A/B vs Stage C
3. **小噪声**：默认数据，比较 baseline / 方法 1 / 方法 2
4. **帧数扩展性**：M=4…50，同一场景
   - 固定使用「M=4 下仍可用」的特征子集，或每档报告有效特征数
5. **噪声扫描**：σ = 0.5, 1.0, 2.0 px
6. **可见性分析**：观测数 vs 深度/帧号
7. **外点鲁棒性**（后续）：向锚帧观测注入偏差，验证 PWMP 的残差可发现

### 6.3 对比方法

| 编号 | 方法 | 内层 | 外层 |
|---|---|---|---|
| B0 | 两帧锚定 baseline | 两视图三角化后冻结 | 只优化非锚帧 |
| M1-WLS | 点加权（可微版） | 加权 LS（IRLS） | Stage B |
| M1-PW | 点加权（论文版） | PWMP pairwise + CRLB | Stage A |
| M2 | 点不加权 | 全局 LS | Stage B |
| M3 | 线不加权 | 两步闭式 | Stage A/B |
| M4 | 线加权 | 待定 | 延后 |

## 7. 模块与接口

建议新增文件：

```text
include/pwmp/
  geometry.h        # 位姿更新、投影、SO3 Exp/Log、Plücker 工具
  features.h        # PointFeature / LineFeature / 观测
  inner_solver.h    # 点/线内层闭式解
  residual.h        # ResidualEvaluator：残差、雅可比、鲁棒权重
  pose_solver.h     # LM/交替、规范约束、收敛
  evaluator.h       # APE、重建误差、统计
src/
  geometry.cpp
  inner_solver.cpp
  residual.cpp
  pose_solver.cpp
  evaluator.cpp
  run_experiments.cpp
tests/
  test_geometry.cpp
  test_inner_solvers.cpp
  test_jacobian.cpp
  test_zero_noise.cpp
```

核心接口草案：

```cpp
struct PointFeature {
  std::vector<int> frames;
  std::vector<Eigen::Vector2d> uv;
  Eigen::Vector3d p_est = Eigen::Vector3d::Zero();
  bool usable = true;
};

struct LineFeature {
  std::vector<int> frames;
  std::vector<Eigen::Vector3d> l_obs;   // a^2+b^2=1
  Eigen::Vector3d d_est, m_est;
  bool usable = true;
};

struct SolverOptions {
  int max_iterations = 50;
  double lambda_init = 1e-4;
  double cost_tol = 1e-6;
  double step_tol = 1e-8;
  bool use_huber = false;
  double huber_delta_px = 3.0;
  bool full_jacobian = false;   // Stage A/B
  bool fix_first_pose = true;
  double scale_constraint_weight = 1e4;
};

struct SolverSummary {
  int iterations = 0;
  double initial_cost = 0.0;
  double final_cost = 0.0;
  double baseline_scale_error = 0.0;
  bool converged = false;
};

class InnerPointSolver {
 public:
  enum class Type { kUnweightedLS, kWeightedLS, kPwmpPairwise };
  static bool solve(Type type, const std::vector<Eigen::Vector3d>& dirs,
                    const std::vector<Eigen::Vector3d>& centers,
                    Eigen::Vector3d* p);
};

class PoseOnlySolver {
 public:
  explicit PoseOnlySolver(const SolverOptions& options);
  SolverSummary solve(const std::vector<PointFeature>& points,
                      const std::vector<LineFeature>& lines,
                      std::vector<Pose>* poses);
};
```

设计原则：`ResidualEvaluator` 只依赖位姿和内层解，不依赖具体优化后端；
后续如果要包 g2o，只需在 `linearizeOplus` 中复用同一套残差/雅可比。

## 8. 分阶段计划与验收

| 阶段 | 内容 | 验收 |
|---|---|---|
| P0 | 几何工具 + 单测 | 投影/光心/Plücker/Exp 往返误差 < 1e-12 |
| P1 | 点内层三套解 + 单测 | 零噪声下 `p*` 等于真值；退化输入可检测 |
| P2 | 交替 LM + 规范约束 + baseline | 零噪声 APE < 1e-6；残差 ~0；收敛 < 50 次 |
| P3 | 点方法 1/2 + Huber；默认数据 | 位置/旋转误差优于初始；运行时间可接受 |
| P4 | Stage B 隐式雅可比（WLS 路径） | 与 Stage C 雅可比相对误差 < 1e-5；收敛更快 |
| P5 | 线方法 3 + 图像空间线残差 | 零噪声端点像素残差 < 1e-6；线重建误差正常 |
| P6 | 帧数/噪声扫描 + 出图 | 同一场景跨 M 结果一致；趋势合理 |
| P7 | 可选 g2o 封装 | 结果与自写版一致；用于 AirSLAM 集成 |

第一批实现范围建议：**P0–P3**，即先把点方法的 baseline、不加权、加权 LS 跑通，
并在默认 50 帧和 M=4/8/16 上验证；线方法随后。

## 9. 风险与对策

| 风险 | 对策 |
|---|---|
| 视差不足/退化 | 跳过 `‖d_ir×d_jr‖` 过小或平面近似的 pair；检查 3×3 条件数 |
| 线残差投影退化 | 检查投影点 `z>0` 与预测线段长度；过短/在相机后时跳过该观测 |
| 规范/尺度误差 | 固定帧 0 + 首尾长基线；不要用相邻短基线定尺度 |
| 初始位姿差导致内层解差 | 先交替几轮；必要时对残差做鲁棒/剔除 |
| 内层与外层目标不一致 | PWMP 用交替；WLS 用 Stage B；数值全微分校验 |
| M=50 性能 | 避免数值全微分；PWMP 只在交替模式下用；线性系统稠密但很小 |
| 特征集随 M 变化 | 帧数对比固定最小 M 的可用特征子集 |
| v 轴/线归一化约定错误 | 几何单测 + 与数据生成器共用 `geometry.h` |
| 优化发散 | LM 阻尼、步长检查、代价单调性；失败时回退上一轮 |

## 10. 已定设计选择

1. 后端：BA 用 g2o；纯位姿用自写 LM/GN
2. 雅可比：纯位姿外层数值差分、内层交替；BA 由 g2o 计算
3. 加权点方法：PWMP pairwise + CRLB 信息融合（加权线性 LS/IRLS 未采用）
4. 规范：固定帧 0 + 首尾基线长度（初始值）软约束
5. Baseline：原始三帧约束用逐点 B/F，不显式存 3D 点
6. 点残差：像素等价三维垂直残差
7. 线残差：严格图像空间残差（观测端点到预测直线的像素距离）；`line_observations.txt` 已增加带噪端点列
8. 方法 4（加权线）：第一版实现标量条件数/深度权重；完整 4×4 协方差融合未实现
9. 评估：APE 主表用 `scale=False`，附 `scale=True`

## 11. 已确定与待确认

已确定：

- 线残差使用**严格图像空间残差**；数据文件已保存带噪观测端点
  （`line_observations.txt`：`frame_id line_id a b c u0 v0 u1 v1`）

待确认：

- ~~Baseline 锚帧是否固定用 `0` 与 `M/2`~~：已决定不采用，统一为固定帧 0 +
  首尾基线长度约束
- 是否在第一批 P0–P3 就把加权 LS 和 PWMP pairwise 都接上，还是先只做不加权
