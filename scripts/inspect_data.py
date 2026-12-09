#!/usr/bin/env python3
"""检查 pwmp_pose_only_sim 生成的数据集。"""

import argparse
from pathlib import Path

import numpy as np


def read_kv(path):
    data = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if parts:
            data[parts[0]] = parts[1:]
    return data


def load(path):
    arr = np.loadtxt(path)
    if arr.size == 0:
        return np.zeros((0, 0))
    return np.atleast_2d(arr)


def observation_hist(obs, num_features):
    if len(obs) == 0 or num_features == 0:
        return np.zeros(num_features, dtype=int)
    return np.bincount(obs[:, 1].astype(int), minlength=num_features)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/dataset")
    parser.add_argument("--plot", action="store_true",
                        help="输出 3D 场景图 scene.png（需要 matplotlib）")
    args = parser.parse_args()

    root = Path(args.data)
    if not root.is_dir():
        raise SystemExit(f"目录不存在: {root}")

    read_kv(root / "metadata.txt")
    K = load(root / "camera_intrinsics.txt")[0]
    poses = load(root / "poses_gt.txt")
    poses_init = load(root / "poses_init.txt")
    points = load(root / "points_gt.txt")
    lines = load(root / "lines_gt.txt")
    point_obs = load(root / "point_observations.txt")
    line_obs = load(root / "line_observations.txt")

    n_frames = poses.shape[0]
    n_points = points.shape[0]
    n_lines = lines.shape[0]
    point_counts = observation_hist(point_obs, n_points)
    line_counts = observation_hist(line_obs, n_lines)

    print("=" * 60)
    print(f"数据集: {root}")
    print(f"内参: fx={K[0]:g} fy={K[1]:g} cx={K[2]:g} cy={K[3]:g} "
          f"size={int(K[4])}x{int(K[5])}")
    print(f"帧数: {n_frames}  点: {n_points}  线: {n_lines}")
    if len(point_counts):
        print(f"点观测: {len(point_obs)}  每点观测 "
              f"[min={point_counts.min()}, max={point_counts.max()}]")
    if len(line_counts):
        print(f"线观测: {len(line_obs)}  每线观测 "
              f"[min={line_counts.min()}, max={line_counts.max()}]")

    centers = np.zeros((0, 3))
    if n_points:
        xyz = points[:, 1:4]
        print(f"点包围盒: min={np.round(xyz.min(axis=0), 3)} "
              f"max={np.round(xyz.max(axis=0), 3)}")
    if n_frames:
        centers = np.array([-row[1:10].reshape(3, 3).T @ row[10:13]
                            for row in poses])
        print(f"相机中心 x 范围: [{centers[:, 0].min():.3f}, "
              f"{centers[:, 0].max():.3f}]")
        print(f"相机中心 y 范围: [{centers[:, 1].min():.3f}, "
              f"{centers[:, 1].max():.3f}]")
        print(f"相机中心 z 范围: [{centers[:, 2].min():.3f}, "
              f"{centers[:, 2].max():.3f}]")

        trans_err = []
        rot_err = []
        for gt, init in zip(poses, poses_init):
            R_gt = gt[1:10].reshape(3, 3)
            R_init = init[1:10].reshape(3, 3)
            c_gt = -R_gt.T @ gt[10:13]
            c_init = -R_init.T @ init[10:13]
            trans_err.append(np.linalg.norm(c_gt - c_init))
            dR = R_init @ R_gt.T
            rot_err.append(np.degrees(
                np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))
        print(f"初始位姿误差: 平移 mean={np.mean(trans_err):.4f} m, "
              f"旋转 mean={np.mean(rot_err):.4f} deg")
    print("=" * 60)

    if not args.plot:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib，跳过绘图")
        return

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    if n_points:
        ax.scatter(points[:, 1], points[:, 2], points[:, 3],
                   s=3, c="gray", alpha=0.5, label="points")
    for row in lines:
        ax.plot([row[1], row[4]], [row[2], row[5]], [row[3], row[6]],
                c="tab:blue", linewidth=1, label="lines" if row[0] == 0 else None)
    if n_frames:
        ax.plot(centers[:, 0], centers[:, 1], centers[:, 2],
                "r-o", markersize=4, label="cameras")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("pwmp_pose_only_sim scene")
    ax.legend()
    out = root / "scene.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"已保存 {out}")

    if n_frames:
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        if n_points:
            ax2.scatter(points[:, 1], points[:, 3], s=3, c="gray", alpha=0.4,
                        label="points (x-z)")
        ax2.plot(centers[:, 0], centers[:, 2], "r-o", markersize=3,
                 label="camera path (x-z)")
        ax2.set_xlabel("X")
        ax2.set_ylabel("Z")
        ax2.set_aspect("equal", adjustable="datalim")
        ax2.set_title("top view (x-z)")
        ax2.legend()
        out2 = root / "trajectory_top.png"
        fig2.savefig(out2, dpi=150, bbox_inches="tight")
        print(f"已保存 {out2}")


if __name__ == "__main__":
    main()
