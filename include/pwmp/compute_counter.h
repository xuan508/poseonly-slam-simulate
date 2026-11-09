#ifndef PWMP_COMPUTE_COUNTER_H_
#define PWMP_COMPUTE_COUNTER_H_

#include <atomic>

namespace pwmp {

// Counts every Edge::computeError() call. With g2o's default numerical
// Jacobians this is dominated by the finite-difference evaluations and is a
// useful cross-method diagnostic.
inline std::atomic<long long>& computeErrorCounter() {
  static std::atomic<long long> counter{0};
  return counter;
}

inline void resetComputeErrorCounter() {
  computeErrorCounter().store(0, std::memory_order_relaxed);
}

inline void countComputeError() {
  computeErrorCounter().fetch_add(1, std::memory_order_relaxed);
}

inline long long computeErrorCount() {
  return computeErrorCounter().load(std::memory_order_relaxed);
}

}  // namespace pwmp

#endif  // PWMP_COMPUTE_COUNTER_H_
