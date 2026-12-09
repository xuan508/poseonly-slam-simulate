#ifndef PWMP_TIMING_REPORT_H_
#define PWMP_TIMING_REPORT_H_

#include <algorithm>
#include <iomanip>
#include <iostream>

#include "pwmp/pose_only.h"

namespace pwmp {

// 打印 g2o 纯位姿求解的阶段耗时拆解（点边 / 线边分开）。
inline void printEdgeTimingReport(const EdgeTiming& t) {
  const double fwd_point = t.point_fwd_inner_ms + t.point_fwd_residual_ms;
  const double fwd_line = t.line_fwd_inner_ms + t.line_fwd_residual_ms;
  const double fwd = fwd_point + fwd_line;
  const double lin = t.point_linearize_total_ms + t.line_linearize_total_ms;
  const double total = t.total_ms;
  const double inner_all = t.point_fwd_inner_ms + t.line_fwd_inner_ms +
                           t.point_linearize_inner_ms +
                           t.line_linearize_inner_ms;
  auto pct = [total](double v) { return total > 0 ? 100.0 * v / total : 0.0; };

  const std::ios_base::fmtflags flags = std::cout.flags();
  const std::streamsize prec = std::cout.precision();
  std::cout << std::fixed << std::setprecision(2);
  std::cout << "\n[timing] g2o 纯位姿耗时拆解  总计 " << total << " ms\n";
  std::cout << "  阶段                           点边(ms)   线边(ms)    合计(ms)   占比\n";
  std::cout << "  前向 computeError(内层+残差)   " << fwd_point << "   "
            << fwd_line << "   " << fwd << "   " << pct(fwd) << "%\n";
  std::cout << "    └ 内层重建                   " << t.point_fwd_inner_ms
            << "   " << t.line_fwd_inner_ms << "   "
            << t.point_fwd_inner_ms + t.line_fwd_inner_ms << "\n";
  std::cout << "    └ 残差评估                   " << t.point_fwd_residual_ms
            << "   " << t.line_fwd_residual_ms << "   "
            << t.point_fwd_residual_ms + t.line_fwd_residual_ms << "\n";
  std::cout << "  雅可比扰动 linearizeOplus      "
            << t.point_linearize_total_ms << "   "
            << t.line_linearize_total_ms << "   " << lin << "   " << pct(lin)
            << "%\n";
  std::cout << "    └ 内层重建(重复三角化)       "
            << t.point_linearize_inner_ms << "   "
            << t.line_linearize_inner_ms << "   "
            << t.point_linearize_inner_ms + t.line_linearize_inner_ms << "\n";
  std::cout << "    └ 残差评估                   "
            << t.point_linearize_residual_ms << "   "
            << t.line_linearize_residual_ms << "   "
            << t.point_linearize_residual_ms + t.line_linearize_residual_ms
            << "\n";
  std::cout << "    └ 扰动开销(oplus/push/写J)   "
            << t.point_linearize_overhead_ms << "   "
            << t.line_linearize_overhead_ms << "   "
            << t.point_linearize_overhead_ms + t.line_linearize_overhead_ms
            << "\n";
  std::cout << "  g2o 组装/线性求解/更新         -        -         "
            << t.solve_ms << "   " << pct(t.solve_ms) << "%\n";
  std::cout << "  合计                           -        -         " << total
            << "   100%\n";
  std::cout << "  内层重建合计(前向+雅可比内) " << inner_all << " ms ("
            << pct(inner_all) << "%)\n";
  std::cout << "  调用次数: 前向 点" << t.point_fwd_calls << "/线"
            << t.line_fwd_calls << ", linearizeOplus 点"
            << t.point_linearize_calls << "/线" << t.line_linearize_calls
            << "\n";
  std::cout.flags(flags);
  std::cout.precision(prec);
}

}  // namespace pwmp

#endif  // PWMP_TIMING_REPORT_H_
