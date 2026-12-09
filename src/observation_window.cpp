#include "pwmp/observation_window.h"

#include <Eigen/Core>

#include "pwmp/feature_window.h"
#include "pwmp/inner_solvers.h"

namespace pwmp {
namespace {

bool validFrame(int frame, const Dataset& data) {
  return frame >= 0 && frame < static_cast<int>(data.poses_init.size());
}

}  // namespace

std::vector<int> selectPointWindow(const Dataset& data,
                                   const std::vector<int>& obs_indices,
                                   int window) {
  const int n = static_cast<int>(obs_indices.size());
  if (window <= 0 || n <= window) return obs_indices;

  std::vector<Eigen::Vector3d> rays(n);
  for (int i = 0; i < n; ++i) {
    const PointObservation& o = data.point_obs[obs_indices[i]];
    if (!validFrame(o.frame_id, data)) return obs_indices;
    rays[i] = observationRay(data.poses_init[o.frame_id], o.uv, data.K);
  }
  const std::vector<int> sel =
      selectDiverseWindow(n, window, [&rays](int a, int b) {
        return rays[a].cross(rays[b]).norm();
      });
  std::vector<int> out;
  out.reserve(sel.size());
  for (int i : sel) out.push_back(obs_indices[i]);
  return out;
}

std::vector<int> selectLineWindow(const Dataset& data,
                                  const std::vector<int>& obs_indices,
                                  int window) {
  const int n = static_cast<int>(obs_indices.size());
  if (window <= 0 || n <= window) return obs_indices;

  std::vector<Eigen::Vector3d> normals(n);
  for (int i = 0; i < n; ++i) {
    const LineObservation& o = data.line_obs[obs_indices[i]];
    if (!validFrame(o.frame_id, data)) return obs_indices;
    normals[i] = linePlaneNormal(data.poses_init[o.frame_id], o.l, data.K);
  }
  const std::vector<int> sel =
      selectDiverseWindow(n, window, [&normals](int a, int b) {
        return normals[a].cross(normals[b]).norm();
      });
  std::vector<int> out;
  out.reserve(sel.size());
  for (int i : sel) out.push_back(obs_indices[i]);
  return out;
}

}  // namespace pwmp
