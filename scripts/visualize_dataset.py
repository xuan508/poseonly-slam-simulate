#!/usr/bin/env python3
"""可视化 pwmp_pose_only_sim 数据集（支持 box/corridor/room 场景）。"""

import argparse
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D


def load(path):
    arr = np.loadtxt(path)
    return np.atleast_2d(arr)


def read_metadata(path):
    data = {}
    if not Path(path).exists():
        return data
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if parts:
            data[parts[0]] = parts[1:]
    return data


def get_float(md, key, default):
    try:
        return float(md[key][0])
    except (KeyError, IndexError, ValueError):
        return default


def get_int(md, key, default):
    try:
        return int(md[key][0])
    except (KeyError, IndexError, ValueError):
        return default


def camera_centers(poses):
    centers = []
    for row in poses:
        R = row[1:10].reshape(3, 3)
        t = row[10:13]
        centers.append(-R.T @ t)
    return np.array(centers)


def surface_of(point, hw, hh, length):
    distances = [
        ("left", abs(point[0] + hw)),
        ("right", abs(point[0] - hw)),
        ("floor", abs(point[1] + hh)),
        ("ceiling", abs(point[1] - hh)),
        ("end", abs(point[2] - length)),
    ]
    return min(distances, key=lambda item: item[1])[0]


SURFACE_COLORS = {
    "left": "#4C72B0",
    "right": "#55A868",
    "floor": "#C44E52",
    "ceiling": "#8172B2",
    "end": "#CCB974",
}

STRUCT_COLOR = "#2B6CB0"
CLUTTER_COLOR = "#DD6B20"


def plot_point(p):
    # 3D 图里让走廊沿水平 y 轴（世界 z），高度沿竖直 z 轴（世界 y）。
    return np.array([p[0], p[2], p[1]])


def draw_frustum(ax, pose, K, scale=0.35, color="#444444"):
    R = pose[1:10].reshape(3, 3)
    t = pose[10:13]
    c = -R.T @ t
    fx, fy, cx, cy = K[0], K[1], K[2], K[3]
    width, height = K[4], K[5]
    corners = [(0, 0), (width, 0), (width, height), (0, height)]
    world = []
    for u, v in corners:
        m = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        d = R.T @ m
        d /= np.linalg.norm(d)
        world.append(c + scale * d)
    cp = plot_point(c)
    for p in world:
        pp = plot_point(p)
        ax.plot([cp[0], pp[0]], [cp[1], pp[1]], [cp[2], pp[2]],
                color=color, linewidth=0.8, alpha=0.7)
    loop = [plot_point(p) for p in world] + [plot_point(world[0])]
    ax.plot([p[0] for p in loop], [p[1] for p in loop],
            [p[2] for p in loop], color=color, linewidth=0.8, alpha=0.7)


def plot_scene_3d(out, poses, points, lines, obstacles, K, hw, hh, length,
                  frame_ids):
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    centers = camera_centers(poses)

    # 走廊线框 + 尽头墙。
    x0, x1 = -hw, hw
    y0, y1 = -hh, hh
    z0, z1 = 0.0, length
    for z in (z0, z1):
        ax.plot([x0, x1, x1, x0, x0], [z, z, z, z, z],
                [y0, y0, y1, y1, y0], color="#999999", linewidth=1.0)
    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        ax.plot([x, x], [z0, z1], [y, y], color="#999999", linewidth=1.0)

    # 遮挡物（世界 y 是高度，映射到图的 z 轴）。
    for box in obstacles:
        bmin, bmax = box[1:4], box[4:7]
        ax.bar3d(bmin[0], bmin[2], bmin[1],
                 bmax[0] - bmin[0], bmax[2] - bmin[2], bmax[1] - bmin[1],
                 color="#888888", alpha=0.25, shade=True)

    # 点：按所在表面着色。
    point_colors = [SURFACE_COLORS[surface_of(p, hw, hh, length)]
                    for p in points]
    ax.scatter(points[:, 0], points[:, 2], points[:, 1],
               c=point_colors, s=18, depthshade=True, label="points")

    # 线：结构线 / 杂乱线。
    for line in lines:
        p0, p1 = line[0:3], line[3:6]
        d = p1 - p0
        d /= np.linalg.norm(d)
        structural = np.sum(np.abs(d) > 0.999) == 1
        color = STRUCT_COLOR if structural else CLUTTER_COLOR
        ax.plot([p0[0], p1[0]], [p0[2], p1[2]], [p0[1], p1[1]],
                color=color, linewidth=2.0, alpha=0.9)

    # 相机轨迹与视锥。
    ax.plot(centers[:, 0], centers[:, 2], centers[:, 1],
            color="#D62728", linewidth=1.5, label="trajectory")
    ax.scatter(centers[:, 0], centers[:, 2], centers[:, 1],
               c="#D62728", s=12, depthshade=False)
    for fid in frame_ids:
        if 0 <= fid < len(poses):
            draw_frustum(ax, poses[fid], K)

    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m, forward)")
    ax.set_zlabel("y (m, up)")
    ax.set_title("D0 scene: corridor, features on surfaces, obstacles, "
                 "camera frustums")
    handles = [
        Line2D([0], [0], color=STRUCT_COLOR, lw=2, label="structural lines"),
        Line2D([0], [0], color=CLUTTER_COLOR, lw=2, label="clutter lines"),
        Line2D([0], [0], color="#D62728", lw=2, label="camera path"),
    ]
    ax.legend(handles=handles, loc="upper left")
    ax.view_init(elev=22, azim=-62)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_views(out, poses, points, lines, obstacles, hw, hh, length):
    centers = camera_centers(poses)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    for ax, ((a, b), labels) in zip(
            axes,
            [((0, 2), ("x (m)", "z (m)")), ((2, 1), ("z (m)", "y (m)"))]):
        # 走廊矩形。
        if a == 0:
            rect = Rectangle((-hw, 0.0), 2 * hw, length, fill=False,
                             edgecolor="#999999", linewidth=1.2)
            ax.add_patch(rect)
        else:
            rect = Rectangle((0.0, -hh), length, 2 * hh, fill=False,
                             edgecolor="#999999", linewidth=1.2)
            ax.add_patch(rect)
        for box in obstacles:
            bmin, bmax = box[1:4], box[4:7]
            if a == 0:
                ax.add_patch(Rectangle((bmin[0], bmin[2]),
                                       bmax[0] - bmin[0], bmax[2] - bmin[2],
                                       color="#888888", alpha=0.35))
            else:
                ax.add_patch(Rectangle((bmin[2], bmin[1]),
                                       bmax[2] - bmin[2], bmax[1] - bmin[1],
                                       color="#888888", alpha=0.35))
        ax.scatter(points[:, a], points[:, b], s=12, c="#555555",
                   alpha=0.7, label="points")
        for line in lines:
            p0, p1 = line[0:3], line[3:6]
            d = p1 - p0
            d /= np.linalg.norm(d)
            structural = np.sum(np.abs(d) > 0.999) == 1
            ax.plot([p0[a], p1[a]], [p0[b], p1[b]],
                    color=STRUCT_COLOR if structural else CLUTTER_COLOR,
                    linewidth=1.5, alpha=0.9)
        ax.plot(centers[:, a], centers[:, b], color="#D62728",
                linewidth=1.5, label="camera path")
        ax.scatter(centers[:, a], centers[:, b], color="#D62728", s=10)
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")

    axes[0].set_title("top view (x-z): obstacles must be navigated around")
    axes[1].set_title("side view (y-z): floor/ceiling features")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_image_observations(out, point_obs, line_obs, lines, K, frame_ids,
                            outliers):
    fx, fy, cx, cy, width, height = K
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, fid in zip(axes.ravel(), frame_ids):
        po = point_obs[point_obs[:, 0].astype(int) == fid]
        lo = line_obs[line_obs[:, 0].astype(int) == fid]
        p_out = np.array([("point", fid, int(pid)) in outliers
                          for pid in po[:, 1]])
        ax.scatter(po[~p_out, 2], po[~p_out, 3], s=10, c="#555555",
                   alpha=0.8, label=f"points ({len(po)})")
        if np.any(p_out):
            ax.scatter(po[p_out, 2], po[p_out, 3], s=45, marker="x",
                       c="#D62728", label=f"point outliers ({p_out.sum()})")
        n_line_out = 0
        for row in lo:
            lid = int(row[1])
            d = lines[lid, 3:6] - lines[lid, 0:3]
            d /= np.linalg.norm(d)
            structural = np.sum(np.abs(d) > 0.999) == 1
            is_out = ("line", fid, lid) in outliers
            n_line_out += int(is_out)
            ax.plot([row[5], row[7]], [row[6], row[8]],
                    color="#D62728" if is_out else
                    (STRUCT_COLOR if structural else CLUTTER_COLOR),
                    linewidth=1.6 if is_out else 1.3,
                    linestyle="--" if is_out else "-", alpha=0.9)
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.2)
        ax.set_title(f"frame {fid}: {len(po)} point obs, {len(lo)} line obs"
                     f" ({p_out.sum()} / {n_line_out} outliers)")
        ax.set_xlabel("u (px)")
        ax.set_ylabel("v (px)")
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("D0 image observations (1 px noise, occlusion, border "
                 "clipping, 2% outliers, track loss; red = outlier)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_timeline(out, point_obs, line_obs, num_points, num_lines,
                  num_frames, points, lines, hw, hh, length):
    # 按表面/类型排序，让结构更直观。
    point_order = sorted(
        range(num_points),
        key=lambda pid: (surface_of(points[pid], hw, hh, length), pid))
    line_order = sorted(
        range(num_lines),
        key=lambda lid: (np.sum(np.abs(
            (lines[lid, 3:6] - lines[lid, 0:3]) /
            np.linalg.norm(lines[lid, 3:6] - lines[lid, 0:3])) > 0.999) != 1,
            lid))

    point_mat = np.zeros((num_points, num_frames), dtype=np.uint8)
    for f, pid, _, _ in point_obs:
        point_mat[int(pid), int(f)] = 1
    line_mat = np.zeros((num_lines, num_frames), dtype=np.uint8)
    for row in line_obs:
        line_mat[int(row[1]), int(row[0])] = 1

    fig, axes = plt.subplots(3, 1, figsize=(11, 9),
                             gridspec_kw={"height_ratios": [3, 2, 1.4]})
    axes[0].imshow(point_mat[point_order], aspect="auto", cmap="Greys",
                   interpolation="nearest")
    axes[0].set_ylabel("point id (sorted by surface)")
    axes[0].set_title("point track visibility (black = observed)")
    axes[1].imshow(line_mat[line_order], aspect="auto", cmap="Greys",
                   interpolation="nearest")
    axes[1].set_ylabel("line id (structural first)")
    axes[1].set_xlabel("frame")
    axes[1].set_title("line track visibility")
    axes[2].plot(np.arange(num_frames), point_mat.sum(axis=0),
                 color="#4C72B0", label="visible points")
    axes[2].plot(np.arange(num_frames), line_mat.sum(axis=0),
                 color="#DD6B20", label="visible lines")
    axes[2].set_xlabel("frame")
    axes[2].set_ylabel("count")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].set_title("visible features per frame (gaps: occlusion, image "
                      "boundary, track loss)")
    for ax in axes[:2]:
        ax.set_xticks([])
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/d0")
    parser.add_argument("--out", default="")
    parser.add_argument("--frames", default="0,16,32,49",
                        help="逗号分隔的帧号，用于视锥和图像观测")
    args = parser.parse_args()

    root = Path(args.data)
    out_dir = Path(args.out) if args.out else root / "viz"
    out_dir.mkdir(parents=True, exist_ok=True)

    md = read_metadata(root / "metadata.txt")
    K = load(root / "camera_intrinsics.txt")[0]
    poses = load(root / "poses_gt.txt")
    points = load(root / "points_gt.txt")[:, 1:4]
    lines = load(root / "lines_gt.txt")[:, 1:7]
    point_obs = load(root / "point_observations.txt")
    line_obs = load(root / "line_observations.txt")
    obstacles_path = root / "obstacles.txt"
    obstacles = load(obstacles_path) if obstacles_path.exists() \
        and obstacles_path.stat().st_size > 0 else np.zeros((0, 7))
    outliers = set()
    outliers_path = root / "outliers.txt"
    if outliers_path.exists():
        for line in outliers_path.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3:
                outliers.add((parts[0], int(parts[1]), int(parts[2])))

    hw = 0.5 * get_float(md, "corridor_width", 3.0)
    hh = 0.5 * get_float(md, "corridor_height", 2.6)
    length = get_float(md, "corridor_length", 12.0)
    frames = [int(x) for x in args.frames.split(",") if x.strip()]

    num_frames = len(poses)
    frames = [f for f in frames if 0 <= f < num_frames]
    frames = sorted(set(frames + [0, num_frames - 1]))

    plot_scene_3d(out_dir / "scene_3d.png", poses, points, lines, obstacles,
                  K, hw, hh, length, frames)
    plot_views(out_dir / "views.png", poses, points, lines, obstacles,
               hw, hh, length)
    plot_image_observations(out_dir / "image_observations.png", point_obs,
                            line_obs, lines, K, frames[:4], outliers)
    plot_timeline(out_dir / "tracks_timeline.png", point_obs, line_obs,
                  len(points), len(lines), num_frames, points, lines,
                  hw, hh, length)

    print(f"已生成可视化到 {out_dir}")


if __name__ == "__main__":
    main()
