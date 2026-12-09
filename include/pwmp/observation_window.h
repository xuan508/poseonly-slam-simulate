#ifndef PWMP_OBSERVATION_WINDOW_H_
#define PWMP_OBSERVATION_WINDOW_H_

#include <vector>

#include "pwmp/dataset.h"

namespace pwmp {

// 把某个特征的观测下标（指向 data.point_obs / data.line_obs）限制为至多
// `window` 个观测组成的几何多样窗口。选择时使用初始位姿，与纯位姿求解器和
// g2o 边保持一致。
// `window <= 0` 或观测数不超过 window 时原样返回输入。
std::vector<int> selectPointWindow(const Dataset& data,
                                   const std::vector<int>& obs_indices,
                                   int window);

std::vector<int> selectLineWindow(const Dataset& data,
                                  const std::vector<int>& obs_indices,
                                  int window);

}  // namespace pwmp

#endif  // PWMP_OBSERVATION_WINDOW_H_
