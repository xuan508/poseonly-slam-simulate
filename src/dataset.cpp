#include "pwmp/dataset.h"

#include <fstream>
#include <iostream>
#include <sstream>

namespace pwmp {
namespace {

bool readIntrinsics(const std::string& path, CameraIntrinsics* K) {
  std::ifstream fin(path);
  if (!fin) return false;
  return static_cast<bool>(fin >> K->fx >> K->fy >> K->cx >> K->cy >>
                           K->width >> K->height);
}

bool readPoses(const std::string& path, std::vector<Pose>* poses) {
  std::ifstream fin(path);
  if (!fin) return false;
  poses->clear();
  int id;
  while (fin >> id) {
    double v[12];
    for (int i = 0; i < 12; ++i) {
      if (!(fin >> v[i])) return false;
    }
    Pose p;
    p.R_cw << v[0], v[1], v[2],
              v[3], v[4], v[5],
              v[6], v[7], v[8];
    p.t_cw << v[9], v[10], v[11];
    poses->push_back(p);
  }
  return !poses->empty();
}

bool readPoints(const std::string& path,
                std::vector<Eigen::Vector3d>* points) {
  std::ifstream fin(path);
  if (!fin) return false;
  points->clear();
  int id;
  while (fin >> id) {
    Eigen::Vector3d p;
    if (!(fin >> p.x() >> p.y() >> p.z())) return false;
    points->push_back(p);
  }
  return true;
}

bool readLines(const std::string& path, std::vector<Line3D>* lines) {
  std::ifstream fin(path);
  if (!fin) return false;
  lines->clear();
  int id;
  while (fin >> id) {
    Line3D line;
    if (!(fin >> line.p0.x() >> line.p0.y() >> line.p0.z() >>
          line.p1.x() >> line.p1.y() >> line.p1.z())) {
      return false;
    }
    lines->push_back(line);
  }
  return true;
}

bool readPointObservations(const std::string& path,
                           std::vector<PointObservation>* obs) {
  std::ifstream fin(path);
  if (!fin) return false;
  obs->clear();
  int frame_id, point_id;
  double u, v;
  while (fin >> frame_id >> point_id >> u >> v) {
    obs->push_back({frame_id, point_id, Eigen::Vector2d(u, v)});
  }
  return true;
}

bool readLineObservations(const std::string& path,
                          std::vector<LineObservation>* obs) {
  std::ifstream fin(path);
  if (!fin) return false;
  obs->clear();
  int frame_id, line_id;
  double a, b, c, u0, v0, u1, v1;
  while (fin >> frame_id >> line_id >> a >> b >> c >> u0 >> v0 >> u1 >> v1) {
    LineObservation o;
    o.frame_id = frame_id;
    o.line_id = line_id;
    o.l = Eigen::Vector3d(a, b, c);
    o.uv0 = Eigen::Vector2d(u0, v0);
    o.uv1 = Eigen::Vector2d(u1, v1);
    obs->push_back(o);
  }
  return true;
}

}  // namespace

bool loadDataset(const std::string& dir, Dataset* data) {
  if (data == nullptr) return false;
  const std::string root = dir + "/";
  if (!readIntrinsics(root + "camera_intrinsics.txt", &data->K) ||
      !readPoses(root + "poses_gt.txt", &data->poses_gt) ||
      !readPoses(root + "poses_init.txt", &data->poses_init) ||
      !readPoints(root + "points_gt.txt", &data->points_gt) ||
      !readLines(root + "lines_gt.txt", &data->lines_gt) ||
      !readPointObservations(root + "point_observations.txt",
                             &data->point_obs) ||
      !readLineObservations(root + "line_observations.txt",
                            &data->line_obs)) {
    return false;
  }
  return data->poses_gt.size() == data->poses_init.size();
}

}  // namespace pwmp
