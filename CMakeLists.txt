cmake_minimum_required(VERSION 3.16)
project(pwmp_pose_only_sim CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Eigen3 REQUIRED)
find_package(g2o REQUIRED)

add_library(pwmp_data STATIC src/data_generator.cpp)
target_include_directories(pwmp_data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pwmp_data PUBLIC Eigen3::Eigen)
target_compile_options(pwmp_data PRIVATE -Wall -Wextra)

add_executable(generate_data src/generate_data.cpp)
target_link_libraries(generate_data PRIVATE pwmp_data)
target_compile_options(generate_data PRIVATE -Wall -Wextra)

# Step 1 BA baselines (point BA and line BA).
add_library(pwmp_ba STATIC
  src/dataset.cpp
  src/triangulation.cpp
  src/evaluator.cpp
  src/g2o_line.cpp
  src/g2o_scale.cpp
  src/ba_point.cpp
  src/ba_line.cpp
  src/ba_joint.cpp
  src/pose_only.cpp
  src/pose_only_ls.cpp
  src/pose_only_line.cpp
  src/pose_only_fusion.cpp
  src/inner_solvers.cpp
  src/observation_window.cpp
  src/g2o_pose_only_edges.cpp
  src/pose_only_g2o_solver.cpp
  vendor/src/vertex_vi_pose.cc
  vendor/src/edge_project_point.cc
)
target_include_directories(pwmp_ba PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/vendor/include
)
target_link_libraries(pwmp_ba PUBLIC
  pwmp_data
  Eigen3::Eigen
  g2o::core
  g2o::types_slam3d
  g2o::types_sba
  g2o::types_slam3d_addons
  g2o::solver_eigen
)

add_executable(run_ba src/run_ba.cpp)
target_link_libraries(run_ba PRIVATE pwmp_ba)

add_executable(run_pose_only src/run_pose_only.cpp)
target_link_libraries(run_pose_only PRIVATE pwmp_ba)

add_executable(run_pose_only_g2o src/run_pose_only_g2o.cpp)
target_link_libraries(run_pose_only_g2o PRIVATE pwmp_ba)

add_executable(run_local_window src/run_local_window.cpp)
target_link_libraries(run_local_window PRIVATE pwmp_ba)

enable_testing()

add_executable(test_data_generator tests/test_data_generator.cpp)
target_link_libraries(test_data_generator PRIVATE pwmp_data)
target_compile_options(test_data_generator PRIVATE -Wall -Wextra)
add_test(NAME data_generator COMMAND test_data_generator)

add_executable(test_ba tests/test_ba.cpp)
target_link_libraries(test_ba PRIVATE pwmp_ba)
target_compile_options(test_ba PRIVATE -Wall -Wextra)
add_test(NAME ba COMMAND test_ba)

add_executable(test_pose_only tests/test_pose_only.cpp)
target_link_libraries(test_pose_only PRIVATE pwmp_ba)
target_compile_options(test_pose_only PRIVATE -Wall -Wextra)
add_test(NAME pose_only COMMAND test_pose_only)
