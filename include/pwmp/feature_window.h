#ifndef PWMP_FEATURE_WINDOW_H_
#define PWMP_FEATURE_WINDOW_H_

#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>

namespace pwmp {

// 确定性最远点采样：从 [0, k) 中挑出至多 W 个下标，使两两 `score` 的最小值
// 最大（越大表示几何上越多样）。从得分最高的一对开始，然后贪心地加入离已选
// 集合最远的下标。
template <typename Score>
std::vector<int> selectDiverseWindow(int k, int W, const Score& score) {
  std::vector<int> selected;
  if (k <= 0) return selected;
  if (W <= 0 || W >= k) {
    selected.resize(k);
    std::iota(selected.begin(), selected.end(), 0);
    return selected;
  }

  int a = 0;
  int b = 1;
  double best = -1.0;
  for (int i = 0; i < k; ++i) {
    for (int j = i + 1; j < k; ++j) {
      const double s = score(i, j);
      if (s > best) {
        best = s;
        a = i;
        b = j;
      }
    }
  }

  std::vector<char> chosen(k, 0);
  chosen[a] = 1;
  chosen[b] = 1;
  selected.push_back(a);
  selected.push_back(b);

  std::vector<double> min_score(k, std::numeric_limits<double>::max());
  for (int i = 0; i < k; ++i) {
    if (chosen[i]) continue;
    min_score[i] = std::min(score(i, a), score(i, b));
  }

  while (static_cast<int>(selected.size()) < W) {
    int best_idx = -1;
    double best_val = -1.0;
    for (int i = 0; i < k; ++i) {
      if (chosen[i]) continue;
      if (min_score[i] > best_val) {
        best_val = min_score[i];
        best_idx = i;
      }
    }
    if (best_idx < 0) break;
    chosen[best_idx] = 1;
    selected.push_back(best_idx);
    for (int i = 0; i < k; ++i) {
      if (chosen[i]) continue;
      min_score[i] = std::min(min_score[i], score(i, best_idx));
    }
  }
  return selected;
}

}  // namespace pwmp

#endif  // PWMP_FEATURE_WINDOW_H_
