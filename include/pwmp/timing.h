#ifndef PWMP_TIMING_H_
#define PWMP_TIMING_H_

#include <chrono>
#include <cstdlib>

namespace pwmp {

// 细粒度计时累加器，用于拆解 g2o 纯位姿求解的耗时：
//   - 前向 computeError：g2o 的 computeActiveErrors / chi2 重算，内含一次
//     内层重建（triangulation）+ 残差评估。
//   - linearizeOplus：数值差分雅可比，内部会对每个顶点维度重新调用
//     computeError（即再次做内层重建与残差评估）。
// 只有显式开启 PWMP_PROFILE 时才收集，避免在正常的计时运行中引入额外
// 时钟读取开销。
struct EdgePhaseTiming {
  // 前向 computeError
  long long point_fwd_inner_ns = 0;
  long long point_fwd_residual_ns = 0;
  long long point_fwd_calls = 0;
  long long line_fwd_inner_ns = 0;
  long long line_fwd_residual_ns = 0;
  long long line_fwd_calls = 0;

  // linearizeOplus 内部嵌套的 computeError
  long long point_jac_inner_ns = 0;
  long long point_jac_residual_ns = 0;
  long long line_jac_inner_ns = 0;
  long long line_jac_residual_ns = 0;

  // linearizeOplus 总墙钟时间（包含上面嵌套的 computeError）
  long long point_linearize_ns = 0;
  long long line_linearize_ns = 0;
  long long point_linearize_calls = 0;
  long long line_linearize_calls = 0;
};

inline EdgePhaseTiming& edgePhaseTiming() {
  static EdgePhaseTiming timing;
  return timing;
}

inline void resetEdgePhaseTiming() { edgePhaseTiming() = EdgePhaseTiming(); }

inline bool edgeProfilingEnabled() {
  static const bool enabled = std::getenv("PWMP_PROFILE") != nullptr;
  return enabled;
}

// 标记当前 computeError 是否由 linearizeOplus 内部触发。
inline bool& insideLinearizeOplus() {
  static bool inside = false;
  return inside;
}

using EdgeProfileClock = std::chrono::steady_clock;

inline long long elapsedNs(EdgeProfileClock::time_point later,
                           EdgeProfileClock::time_point earlier) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(later - earlier)
      .count();
}

}  // namespace pwmp

#endif  // PWMP_TIMING_H_
