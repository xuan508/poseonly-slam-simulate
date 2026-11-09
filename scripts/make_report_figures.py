#!/usr/bin/env python3
"""Generate supplementary figures for the PWMP report.

Reads the existing result files (default dataset) and the frame-count sweep
under results_sweep/, and writes figures to results/report_figures/.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHODS = [
    # key, display name, output dir, color
    ("point_ba", "Point BA", "results/ba", "point_ba", "#1f77b4"),
    ("original3frame", "Original 3-frame", "results/pose_only/original3frame", None, "#ff7f0e"),
    ("point_unweighted", "Point unweighted", "results/pose_only/point_unweighted", None, "#d62728"),
    ("point_weighted", "Point weighted (PWMP)", "results/pose_only/point_weighted", None, "#9467bd"),
]
LINE_METHODS = [
    ("line_ba", "Line BA", "results/ba", "line_ba", "#8c564b"),
    ("line_unweighted", "Line unweighted", "results/pose_only/line_unweighted", None, "#2ca02c"),
    ("line_weighted", "Line weighted (PWMP)", "results/pose_only/line_weighted", None, "#17becf"),
]

SWEEP_METHODS = [
    ("point_ba", "Point BA", "ba", "point_ba", "#1f77b4", "-"),
    ("original3frame", "Original 3-frame", "original3frame", None, "#ff7f0e", "-"),
    ("point_unweighted", "Point unweighted", "point_unweighted", None, "#d62728", "-"),
    ("point_weighted", "Point weighted", "point_weighted", None, "#9467bd", "-"),
    ("line_ba", "Line BA", "ba", "line_ba", "#8c564b", "--"),
    ("line_unweighted", "Line unweighted", "line_unweighted", None, "#2ca02c", "--"),
    ("line_weighted", "Line weighted", "line_weighted", None, "#17becf", "--"),
]


def load_poses(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return rotation matrices (M,3,3) and camera centers (M,3)."""
    data = np.loadtxt(path, ndmin=2)
    rots = data[:, 1:10].reshape(-1, 3, 3)
    t = data[:, 10:13]
    centers = -np.einsum("nji,nj->ni", rots, t)
    return rots, centers


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigid alignment (no scale) with dst ~= R @ src + t."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    H = (dst - mu_d).T @ (src - mu_s)
    U, _, Vt = np.linalg.svd(H)
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    t = mu_d - R @ mu_s
    return R, t


def rotation_error_deg(R_est: np.ndarray, R_gt: np.ndarray) -> np.ndarray:
    dR = R_est @ R_gt.transpose(0, 2, 1)
    c = np.clip((np.trace(dR, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(c))


def compute_per_frame_errors(est_poses: Path, gt_poses: Path):
    R_est, c_est = load_poses(est_poses)
    R_gt, c_gt = load_poses(gt_poses)
    R_align, t_align = umeyama(c_est, c_gt)
    aligned = c_est @ R_align.T + t_align
    pos_err = np.linalg.norm(aligned - c_gt, axis=1)
    rot_err = rotation_error_deg(R_est, R_gt)
    return c_est, c_gt, aligned, pos_err, rot_err, R_align, t_align


def load_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, ndmin=2)
    return data[:, 0].astype(int), data[:, 1:4]


def load_lines(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.loadtxt(path, ndmin=2)
    ids = data[:, 0].astype(int)
    q = data[:, 1:4]
    d = data[:, 4:7]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return ids, q, d


def load_gt_lines(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, ndmin=2)
    d = data[:, 4:7] - data[:, 1:4]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    q = data[:, 1:4]
    return q, d


def per_point_errors(est_path: Path, gt_path: Path) -> np.ndarray:
    ids, est = load_points(est_path)
    gt_ids, gt = load_points(gt_path)
    gt_map = {int(i): p for i, p in zip(gt_ids, gt)}
    pairs = [(p, gt_map[int(i)]) for i, p in zip(ids, est) if int(i) in gt_map]
    est_v = np.array([p for p, _ in pairs])
    gt_v = np.array([g for _, g in pairs])
    R, t = umeyama(est_v, gt_v)
    return np.linalg.norm(est_v @ R.T + t - gt_v, axis=1)


def per_line_errors(est_path: Path, gt_path: Path) -> tuple[np.ndarray, np.ndarray]:
    ids, q, d = load_lines(est_path)
    gt_q, gt_d = load_gt_lines(gt_path)
    dir_err, dist_err = [], []
    for i, qi, di in zip(ids, q, d):
        if i < 0 or i >= len(gt_q):
            continue
        dot = np.clip(abs(di @ gt_d[i]), -1.0, 1.0)
        dir_err.append(np.arccos(dot))
        delta = gt_q[i] - qi
        dist_err.append(np.linalg.norm(delta - (delta @ di) * di))
    return np.array(dir_err), np.array(dist_err)


def load_summary(path: Path, section: str | None = None) -> dict:
    """Parse flat key-value or [section] key-value summaries."""
    result: dict[str, str] = {}
    current = None
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
            continue
        if section is not None and current != section:
            continue
        parts = line.split()
        if len(parts) >= 2:
            result[parts[0]] = parts[1]
    return result


def parse_summary_for(path: Path, section: str | None) -> dict:
    text = path.read_text()
    has_sections = any(l.strip().startswith("[") for l in text.splitlines())
    if not has_sections:
        return load_summary(path, None)
    return load_summary(path, section)


def observation_counts(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    pt = np.loadtxt(data_dir / "point_observations.txt", ndmin=2)
    ln = np.loadtxt(data_dir / "line_observations.txt", ndmin=2)
    pt_counts = np.bincount(pt[:, 1].astype(int))
    ln_counts = np.bincount(ln[:, 1].astype(int))
    return pt_counts, ln_counts


def read_sweep(root: Path) -> list[dict]:
    rows = []
    for frames in [4, 8, 16, 25, 50]:
        for key, label, subdir, section, color, style in SWEEP_METHODS:
            summary = root / f"f{frames}" / subdir / "summary.txt"
            if not summary.exists():
                continue
            fields = parse_summary_for(summary, section)
            if fields.get("ok") != "1":
                continue
            rows.append(
                {
                    "frames": frames,
                    "key": key,
                    "label": label,
                    "color": color,
                    "style": style,
                    "ape": float(fields["ape_aligned_rmse"]),
                    "free_ape": float(fields["free_ape_aligned_rmse"]),
                    "rot": float(fields["rot_mean_deg"]),
                    "time": float(fields["time_ms"]),
                }
            )
    return rows


def read_noise(root: Path) -> list[dict]:
    rows = []
    for tag, sigma in [("s05", 0.5), ("s10", 1.0), ("s20", 2.0)]:
        for key, label, subdir, section, color, style in SWEEP_METHODS:
            summary = root / tag / subdir / "summary.txt"
            if not summary.exists():
                continue
            fields = parse_summary_for(summary, section)
            if fields.get("ok") != "1":
                continue
            row = {
                "sigma": sigma,
                "key": key,
                "label": label,
                "color": color,
                "style": style,
                "ape": float(fields["ape_aligned_rmse"]),
                "free_ape": float(fields["free_ape_aligned_rmse"]),
                "rot": float(fields["rot_mean_deg"]),
                "time": float(fields["time_ms"]),
            }
            if "point_rmse_aligned" in fields:
                row["feature"] = float(fields["point_rmse_aligned"])
            elif "line_dist_mean_m" in fields:
                row["feature"] = float(fields["line_dist_mean_m"])
            rows.append(row)
    return rows


def style_axes(ax):
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--sweep", default="results_sweep")
    parser.add_argument("--noise", default="results_noise")
    parser.add_argument("--out", default="results/report_figures")
    args = parser.parse_args()

    root = Path(args.root)
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)
    data_dir = root / "data/dataset"
    gt_poses = data_dir / "poses_gt.txt"
    init_poses = data_dir / "poses_init.txt"

    # ---------------------------------------------------------------- trajectory
    fig, axes = plt.subplots(3, 2, figsize=(13, 13))
    _, gt_centers = load_poses(gt_poses)
    _, init_centers = load_poses(init_poses)
    R_init, t_init = umeyama(init_centers, gt_centers)
    init_aligned = init_centers @ R_init.T + t_init

    # (a) Scene overview: 3D point cloud, line segments and GT trajectory (x-z view).
    ax = axes[0, 0]
    _, gt_points = load_points(data_dir / "points_gt.txt")
    ax.scatter(gt_points[:, 0], gt_points[:, 2], s=8, color="#1f77b4", alpha=0.6,
               label="3D points")
    gt_line_data = np.loadtxt(data_dir / "lines_gt.txt", ndmin=2)
    for row in gt_line_data:
        ax.plot([row[1], row[4]], [row[3], row[6]], color="#2ca02c",
                linewidth=0.8, alpha=0.7)
    ax.plot(gt_centers[:, 0], gt_centers[:, 2], "k-", linewidth=2.5,
            label="GT camera path")
    ax.scatter(gt_centers[::10, 0], gt_centers[::10, 2], s=20, color="k", zorder=3)
    ax.set_title("(a) Scene overview (x-z view)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_xlim(-6, 6)
    ax.set_ylim(-0.5, 8.5)
    ax.legend(fontsize=8, loc="upper right")
    style_axes(ax)

    # (b) CDF of per-frame translation errors over all methods.
    ax = axes[0, 1]
    _, _, _, init_err, _, _, _ = compute_per_frame_errors(init_poses, gt_poses)
    ax.plot(np.sort(init_err), np.arange(1, len(init_err) + 1) / len(init_err),
            "--", color="gray", linewidth=1.3, label="Initial")
    for method_group in (METHODS, LINE_METHODS):
        for key, label, rel_path, section, color in method_group:
            summary = root / rel_path / "summary.txt"
            if not summary.exists():
                continue
            poses = root / rel_path / f"{section}_poses.txt" if section else root / rel_path / "poses_est.txt"
            _, _, _, pos_err, _, _, _ = compute_per_frame_errors(poses, gt_poses)
            ax.plot(np.sort(pos_err), np.arange(1, len(pos_err) + 1) / len(pos_err),
                    color=color, linewidth=1.5,
                    linestyle="--" if method_group is LINE_METHODS else "-",
                    label=label)
    ax.set_xscale("log")
    ax.set_title("(b) Per-frame translation error (CDF)")
    ax.set_xlabel("error (m)")
    ax.set_ylabel("cumulative fraction")
    ax.legend(fontsize=7)
    style_axes(ax)

    for col, method_group in enumerate([METHODS, LINE_METHODS]):
        # Position error per frame
        ax = axes[1, col]
        _, _, _, init_err, _, _, _ = compute_per_frame_errors(init_poses, gt_poses)
        ax.plot(np.arange(len(init_err)), init_err, "o--", color="gray",
                linewidth=1.0, markersize=3, label="Initial")
        for key, label, rel_path, section, color in method_group:
            summary = root / rel_path / "summary.txt"
            if not summary.exists():
                continue
            poses = root / rel_path / f"{section}_poses.txt" if section else root / rel_path / "poses_est.txt"
            _, _, _, pos_err, _, _, _ = compute_per_frame_errors(poses, gt_poses)
            ax.plot(np.arange(len(pos_err)), pos_err, "-", color=color,
                    linewidth=1.4, label=label)
        ax.set_yscale("log")
        ax.set_title(f"({'cd'[col]}) Per-frame translation error ({'point' if col == 0 else 'line'} methods)")
        ax.set_xlabel("frame index")
        ax.set_ylabel("position error (m)")
        ax.legend(fontsize=8)
        style_axes(ax)

        # Rotation error per frame
        ax = axes[2, col]
        _, _, _, _, init_rot, _, _ = compute_per_frame_errors(init_poses, gt_poses)
        ax.plot(np.arange(len(init_rot)), init_rot, "o--", color="gray",
                linewidth=1.0, markersize=3, label="Initial")
        for key, label, rel_path, section, color in method_group:
            summary = root / rel_path / "summary.txt"
            if not summary.exists():
                continue
            poses = root / rel_path / f"{section}_poses.txt" if section else root / rel_path / "poses_est.txt"
            _, _, _, _, rot_err, _, _ = compute_per_frame_errors(poses, gt_poses)
            ax.plot(np.arange(len(rot_err)), rot_err, "-", color=color,
                    linewidth=1.4, label=label)
        ax.set_title(f"({'ef'[col]}) Per-frame rotation error ({'point' if col == 0 else 'line'} methods)")
        ax.set_xlabel("frame index")
        ax.set_ylabel("rotation error (deg)")
        ax.legend(fontsize=8)
        style_axes(ax)

    fig.suptitle(
        "Trajectory and per-frame error (default 50-frame dataset, aligned to GT)",
        fontsize=15, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "trajectory_per_frame_errors.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------- observation counts
    pt_counts, ln_counts = observation_counts(data_dir)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    ax = axes[0]
    ax.hist(pt_counts, bins=20, color="#1f77b4", edgecolor="white", alpha=0.85)
    ax.axvline(pt_counts.mean(), color="#d62728", linestyle="--", linewidth=1.5,
               label=f"mean = {pt_counts.mean():.1f}")
    ax.set_title("(a) Observations per 3D point")
    ax.set_xlabel("number of observing frames")
    ax.set_ylabel("point count")
    ax.legend()
    style_axes(ax)

    ax = axes[1]
    ax.hist(ln_counts, bins=20, color="#2ca02c", edgecolor="white", alpha=0.85)
    ax.axvline(ln_counts.mean(), color="#d62728", linestyle="--", linewidth=1.5,
               label=f"mean = {ln_counts.mean():.1f}")
    ax.set_title("(b) Observations per 3D line segment")
    ax.set_xlabel("number of observing frames")
    ax.set_ylabel("line count")
    ax.legend()
    style_axes(ax)

    fig.suptitle("Visibility statistics (50 frames, 200 points, 50 lines)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "observation_stats.png", dpi=180)
    plt.close(fig)

    # ---------------------------------------------------------- feature errors
    fig = plt.figure(figsize=(14, 4.6))
    ax1 = fig.add_subplot(1, 3, 1)
    for key, label, rel_path, section, color in METHODS:
        points = root / rel_path / (f"{section}_points.txt" if section else "points_est.txt")
        if not points.exists():
            continue
        err = np.sort(per_point_errors(points, data_dir / "points_gt.txt"))
        ax1.plot(err, np.arange(1, len(err) + 1) / len(err), color=color,
                 linewidth=1.6, label=label)
    ax1.set_title("(a) Point reconstruction error (CDF)")
    ax1.set_xlabel("aligned error (m)")
    ax1.set_ylabel("cumulative fraction")
    ax1.set_xscale("log")
    ax1.legend(fontsize=8)
    style_axes(ax1)

    ax2 = fig.add_subplot(1, 3, 2)
    ax3 = fig.add_subplot(1, 3, 3)
    for key, label, rel_path, section, color in LINE_METHODS:
        lines = root / rel_path / ("line_ba_lines.txt" if section else "lines_est.txt")
        if not lines.exists():
            continue
        dir_err, dist_err = per_line_errors(lines, data_dir / "lines_gt.txt")
        ax2.plot(np.sort(dir_err), np.arange(1, len(dir_err) + 1) / len(dir_err),
                 color=color, linewidth=1.6, label=label)
        ax3.plot(np.sort(dist_err), np.arange(1, len(dist_err) + 1) / len(dist_err),
                 color=color, linewidth=1.6, label=label)
    ax2.set_title("(b) Line direction error (CDF)")
    ax2.set_xlabel("direction error (rad)")
    ax2.set_ylabel("cumulative fraction")
    ax2.legend(fontsize=8)
    style_axes(ax2)
    ax3.set_title("(c) Line perpendicular distance error (CDF)")
    ax3.set_xlabel("distance error (m)")
    ax3.set_ylabel("cumulative fraction")
    ax3.legend(fontsize=8)
    style_axes(ax3)

    fig.suptitle("Feature reconstruction error distributions", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "feature_error_cdf.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------- frame sweep
    rows = read_sweep(root / args.sweep)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = [
        ("ape", "(a) APE (aligned) vs number of frames", "APE (m)"),
        ("free_ape", "(b) Free-frame APE (aligned) vs frames", "free APE (m)"),
        ("rot", "(c) Mean rotation error vs frames", "rotation error (deg)"),
    ]
    for ax, (field, title, ylabel) in zip(axes.flat[:3], panels):
        for key, label, _, _, color, style in SWEEP_METHODS:
            xs = sorted({r["frames"] for r in rows if r["key"] == key})
            ys = [next(r[field] for r in rows if r["key"] == key and r["frames"] == x) for x in xs]
            if not xs:
                continue
            marker = "s" if style == "--" else "o"
            ax.plot(xs, ys, style, marker=marker, markersize=6, linewidth=1.6,
                    color=color, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks([4, 8, 16, 25, 50])
        ax.set_xticklabels(["4", "8", "16", "25", "50"])
        ax.set_title(title)
        ax.set_xlabel("number of frames")
        ax.set_ylabel(ylabel)
        if field in ("ape", "free_ape"):
            ax.set_yscale("log")
        ax.legend(fontsize=7.5, ncol=2)
        style_axes(ax)

    ax = axes.flat[3]
    for key, label, _, _, color, style in SWEEP_METHODS:
        xs = sorted({r["frames"] for r in rows if r["key"] == key})
        ys = [next(r["time"] for r in rows if r["key"] == key and r["frames"] == x) for x in xs]
        if not xs:
            continue
        marker = "s" if style == "--" else "o"
        ax.plot(xs, ys, style, marker=marker, markersize=6, linewidth=1.6,
                color=color, label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([4, 8, 16, 25, 50])
    ax.set_xticklabels(["4", "8", "16", "25", "50"])
    ax.set_title("(d) Runtime vs number of frames")
    ax.set_xlabel("number of frames")
    ax.set_ylabel("time (ms)")
    ax.legend(fontsize=7.5, ncol=2)
    style_axes(ax)

    fig.suptitle("Frame-count scalability (same 3D scene, seed 42)",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "frame_sweep.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------- noise sweep
    rows = read_noise(root / args.noise)
    point_keys = {"point_ba", "original3frame", "point_unweighted", "point_weighted"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for ax, keys, title in [
        (axes[0, 0], point_keys, "(a) Point methods: APE vs pixel noise"),
        (axes[0, 1], None, "(b) Line methods: APE vs pixel noise"),
    ]:
        for key, label, _, _, color, style in SWEEP_METHODS:
            if keys is not None and key not in keys:
                continue
            if keys is None and key in point_keys:
                continue
            xs = sorted({r["sigma"] for r in rows if r["key"] == key})
            ys = [next(r["ape"] for r in rows if r["key"] == key and r["sigma"] == x) for x in xs]
            if not xs:
                continue
            marker = "s" if style == "--" else "o"
            ax.plot(xs, ys, style, marker=marker, markersize=6, linewidth=1.6,
                    color=color, label=label)
        ax.set_xticks([0.5, 1.0, 2.0])
        ax.set_xticklabels(["0.5", "1.0", "2.0"])
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("pixel noise σ (px)")
        ax.set_ylabel("APE (m)")
        ax.legend(fontsize=8)
        style_axes(ax)

    ax = axes[1, 0]
    for key, label, _, _, color, style in SWEEP_METHODS:
        xs = sorted({r["sigma"] for r in rows if r["key"] == key})
        ys = [next(r["rot"] for r in rows if r["key"] == key and r["sigma"] == x) for x in xs]
        if not xs:
            continue
        marker = "s" if style == "--" else "o"
        ax.plot(xs, ys, style, marker=marker, markersize=6, linewidth=1.6,
                color=color, label=label)
    ax.set_xticks([0.5, 1.0, 2.0])
    ax.set_xticklabels(["0.5", "1.0", "2.0"])
    ax.set_title("(c) Mean rotation error vs pixel noise")
    ax.set_xlabel("pixel noise σ (px)")
    ax.set_ylabel("rotation error (deg)")
    ax.legend(fontsize=7.5, ncol=2)
    style_axes(ax)

    ax = axes[1, 1]
    for key, label, _, _, color, style in SWEEP_METHODS:
        xs = sorted({r["sigma"] for r in rows if r["key"] == key and "feature" in r})
        ys = [next(r["feature"] for r in rows if r["key"] == key and r["sigma"] == x and "feature" in r) for x in xs]
        if not xs:
            continue
        marker = "s" if style == "--" else "o"
        suffix = " (line dist.)" if style == "--" else " (point RMSE)"
        ax.plot(xs, ys, style, marker=marker, markersize=6, linewidth=1.6,
                color=color, label=label + suffix)
    ax.set_xticks([0.5, 1.0, 2.0])
    ax.set_xticklabels(["0.5", "1.0", "2.0"])
    ax.set_title("(d) Feature reconstruction vs pixel noise")
    ax.set_xlabel("pixel noise σ (px)")
    ax.set_ylabel("error (m)")
    ax.legend(fontsize=7)
    style_axes(ax)

    fig.suptitle("Pixel-noise robustness (50 frames, fixed scene and initial poses)",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "noise_sweep.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------- iteration budget
    iter_csv = root / "results_iter/iteration_sweep.csv"
    if iter_csv.exists():
        rows = list(csv.DictReader(iter_csv.open()))
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        styles = {
            "point_unweighted": ("Point unweighted", "#d62728", "-"),
            "point_weighted": ("Point weighted (PWMP)", "#9467bd", "-"),
        }
        ax = axes[0]
        for key, (label, color, style) in styles.items():
            sub = [r for r in rows if r["method"] == key]
            xs = [int(r["iterations"]) for r in sub]
            ax.plot(xs, [float(r["ape"]) for r in sub], style, marker="o",
                    color=color, linewidth=1.6, label=label + " (APE)")
            ax.plot(xs, [float(r["free_ape"]) for r in sub], "--", marker="s",
                    color=color, linewidth=1.2, alpha=0.8, label=label + " (free APE)")
        ax.set_title("(a) Pose error vs iteration budget")
        ax.set_xlabel("iterations (early stop)")
        ax.set_ylabel("error (m)")
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 30, 50, 100])
        ax.set_xticklabels(["5", "10", "20", "30", "50", "100"])
        ax.legend(fontsize=7)
        style_axes(ax)

        ax = axes[1]
        for key, (label, color, style) in styles.items():
            sub = [r for r in rows if r["method"] == key]
            ax.plot([int(r["iterations"]) for r in sub],
                    [float(r["point_rmse"]) for r in sub], style, marker="o",
                    color=color, linewidth=1.6, label=label)
        ax.set_title("(b) Point reconstruction vs iteration budget")
        ax.set_xlabel("iterations (early stop)")
        ax.set_ylabel("aligned point RMSE (m)")
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 30, 50, 100])
        ax.set_xticklabels(["5", "10", "20", "30", "50", "100"])
        ax.legend(fontsize=8)
        style_axes(ax)

        ax = axes[2]
        for key, (label, color, style) in styles.items():
            sub = [r for r in rows if r["method"] == key]
            ax.plot([int(r["iterations"]) for r in sub],
                    [float(r["chi2"]) for r in sub], style, marker="o",
                    color=color, linewidth=1.6, label=label)
        ax.set_title("(c) Final chi2 vs iteration budget")
        ax.set_xlabel("iterations (early stop)")
        ax.set_ylabel("chi2")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([5, 10, 20, 30, 50, 100])
        ax.set_xticklabels(["5", "10", "20", "30", "50", "100"])
        ax.legend(fontsize=8)
        style_axes(ax)

        fig.suptitle("Early stopping trade-off (50 frames, σ = 1 px, point methods)",
                     fontsize=14, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(out / "iteration_sensitivity.png", dpi=180)
        plt.close(fig)

    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()
