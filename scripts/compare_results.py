#!/usr/bin/env python3
"""Compare pose-only / BA method summaries under results/.

The script auto-discovers ``results/**/summary.txt``. A summary file is either:

* a flat key-value file (one method), or
* sections such as ``[point_ba]`` followed by key-value lines.

Recognised keys (missing values are shown as "—"):

    method, category, ok, edges, iterations, time_ms,
    init_ape_aligned_rmse, init_free_ape_aligned_rmse, init_rot_mean_deg,
    initial_chi2, final_chi2,
    ape_aligned_rmse, ape_unaligned_rmse, free_ape_aligned_rmse,
    rot_mean_deg, free_rot_mean_deg,
    point_count, point_rmse, point_rmse_aligned,
    line_count, line_dir_mean_rad, line_dist_mean_m

Outputs:
    results/comparison/comparison.csv
    results/comparison/comparison.md
    results/comparison/comparison_point.png
    results/comparison/comparison_line.png
    results/comparison/comparison_fusion.png
    results/comparison/comparison_*_efficiency.png
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:  # pragma: no cover
    HAS_MPL = False


# Group the comparison by feature type first: all point methods together,
# then all line methods.
FEATURE_ORDER = {
    "initial": -1,
    "point_ba": 0,
    "pose_point": 0,
    "line_ba": 1,
    "pose_line": 1,
    "fusion": 2,
    "unknown": 3,
}

METHOD_ORDER = {
    "Initial poses": -1,
    "Point BA": 0,
    "Original 3-frame pose-only": 1,
    "Point unweighted pose-only": 2,
    "Point weighted pose-only (PWMP)": 3,
    "Line BA": 4,
    "Line unweighted pose-only": 5,
    "Line weighted pose-only (PWMP)": 6,
    "Point-line BA": 7,
    "Point-line unweighted pose-only": 8,
    "Point-line weighted pose-only (PWMP)": 9,
}

FEATURE_LABELS = {
    "initial": "initial",
    "point_ba": "point",
    "pose_point": "point",
    "line_ba": "line",
    "pose_line": "line",
    "fusion": "fusion",
    "unknown": "unknown",
}

CATEGORY_COLORS = {
    "initial": "#FF6B6B",
    "point_ba": "#2E86AB",
    "line_ba": "#A23B72",
    "pose_point": "#F18F01",
    "pose_line": "#06A77D",
    "fusion": "#6C4AB6",
    "unknown": "#777777",
}

CATEGORY_LABELS = {
    "initial": "initial",
    "point_ba": "point BA",
    "line_ba": "line BA",
    "pose_point": "pose-only point",
    "pose_line": "pose-only line",
    "fusion": "fusion",
    "unknown": "unknown",
}


def load_summary(path):
    """Return (global_kv, sections). Values are float when possible."""
    global_kv = {}
    sections = {}
    current = global_kv
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1].strip()
            sections[name] = {}
            current = sections[name]
            continue
        parts = line.split(None, 1)
        key = parts[0]
        value = parts[1].strip() if len(parts) > 1 else ""
        try:
            value = float(value)
        except ValueError:
            pass
        current[key] = value
    return global_kv, sections


def as_float(kv, key, default=float("nan")):
    value = kv.get(key)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def as_int(kv, key, default=0):
    value = as_float(kv, key, float("nan"))
    if not math.isfinite(value):
        return default
    return int(value)


def make_entry(name, category, kv, source):
    chi2_initial = as_float(kv, "initial_chi2")
    chi2_final = as_float(kv, "final_chi2")
    chi2_ratio = (
        chi2_final / chi2_initial
        if math.isfinite(chi2_initial) and chi2_initial > 0 and math.isfinite(chi2_final)
        else float("nan")
    )
    return {
        "name": str(name),
        "category": str(category),
        "source": source,
        "ok": as_int(kv, "ok", 1),
        "edges": as_int(kv, "edges", 0),
        "iterations": as_int(kv, "iterations", 0),
        "time_ms": as_float(kv, "time_ms"),
        "init_ape": as_float(kv, "init_ape_aligned_rmse"),
        "init_free_ape": as_float(kv, "init_free_ape_aligned_rmse"),
        "init_rot": as_float(kv, "init_rot_mean_deg"),
        "chi2_initial": chi2_initial,
        "chi2_final": chi2_final,
        "chi2_ratio": chi2_ratio,
        "ape": as_float(kv, "ape_aligned_rmse"),
        "ape_sim": as_float(kv, "ape_sim_aligned_rmse"),
        "along": as_float(kv, "along_track_rmse"),
        "cross": as_float(kv, "cross_track_rmse"),
        "scale_ratio": as_float(kv, "scale_ratio"),
        "huber_clip": as_float(kv, "huber_clipped_fraction"),
        "converged": as_int(kv, "converged", 0),
        "stop_reason": kv.get("stop_reason", ""),
        "last_rel": as_float(kv, "last_relative_change"),
        "ape_unaligned": as_float(kv, "ape_unaligned_rmse"),
        "free_ape": as_float(kv, "free_ape_aligned_rmse"),
        "free_ape_sim": as_float(kv, "free_ape_sim_aligned_rmse"),
        "rot": as_float(kv, "rot_mean_deg"),
        "free_rot": as_float(kv, "free_rot_mean_deg"),
        "point_count": as_int(kv, "point_count", 0),
        "point_rmse": as_float(kv, "point_rmse"),
        "point_rmse_aligned": as_float(kv, "point_rmse_aligned"),
        "line_count": as_int(kv, "line_count", 0),
        "line_dir": as_float(kv, "line_dir_mean_rad"),
        "line_dist": as_float(kv, "line_dist_mean_m"),
        "num_vertices": as_int(kv, "num_vertices", 0),
        "graph_dimension": as_int(kv, "graph_dimension", 0),
        "linear_system_dim": as_int(kv, "linear_system_dim", 0),
        "num_fixed": as_int(kv, "num_fixed", 0),
        "num_marginalized": as_int(kv, "num_marginalized", 0),
        "compute_error_calls": as_int(kv, "compute_error_calls", 0),
        "ce_per_iter": (
            as_int(kv, "compute_error_calls", 0) / as_int(kv, "iterations", 0)
            if as_int(kv, "iterations", 0) > 0
            else float("nan")
        ),
    }


def make_initial_entry(entries):
    """Add the shared initial-pose baseline as a row."""
    if not entries:
        return entries
    first = entries[0]
    nan = float("nan")
    initial = {
        "name": "Initial poses",
        "category": "initial",
        "source": first["source"],
        "ok": 1,
        "edges": nan,
        "iterations": nan,
        "time_ms": nan,
        "init_ape": first["init_ape"],
        "init_free_ape": first["init_free_ape"],
        "init_rot": first["init_rot"],
        "chi2_initial": nan,
        "chi2_final": nan,
        "chi2_ratio": nan,
        "ape": first["init_ape"],
        "ape_sim": first["init_ape"],
        "along": nan,
        "cross": nan,
        "scale_ratio": nan,
        "huber_clip": nan,
        "converged": nan,
        "stop_reason": "—",
        "last_rel": nan,
        "ape_unaligned": nan,
        "free_ape": first["init_free_ape"],
        "free_ape_sim": first["init_free_ape"],
        "rot": first["init_rot"],
        "free_rot": first["init_rot"],
        "point_count": 0,
        "point_rmse": nan,
        "point_rmse_aligned": nan,
        "line_count": 0,
        "line_dir": nan,
        "line_dist": nan,
        "num_vertices": nan,
        "graph_dimension": nan,
        "linear_system_dim": nan,
        "num_fixed": nan,
        "num_marginalized": nan,
        "compute_error_calls": nan,
        "ce_per_iter": nan,
    }
    return [initial] + entries


def discover(results_dir):
    entries = []
    for path in sorted(results_dir.rglob("summary.txt")):
        if "comparison" in path.parts:
            continue
        global_kv, sections = load_summary(path)
        rel = path.parent.relative_to(results_dir)
        if sections:
            for section, kv in sections.items():
                merged = dict(global_kv)
                merged.update(kv)
                name = merged.get("method", f"{rel}:{section}")
                category = merged.get("category", section)
                entries.append(make_entry(name, category, merged, str(path)))
        else:
            name = global_kv.get("method", str(rel))
            category = global_kv.get("category", "unknown")
            entries.append(make_entry(name, category, global_kv, str(path)))
    entries.sort(
        key=lambda e: (
            FEATURE_ORDER.get(e["category"], 2),
            METHOD_ORDER.get(e["name"], 99),
            e["name"],
        )
    )
    return entries


def fmt(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, float) and not math.isfinite(value):
        return "—"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{value:.{digits}f}"


def is_finite_number(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return math.isfinite(float(value))
    return False


def write_table(entries, out_dir):
    headers = [
        "Method",
        "Feature",
        "Type",
        "Edges",
        "Iters",
        "Stop",
        "Time(ms)",
        "APE fixed gauge(m)",
        "APE scale free(m)",
        "Along(m)",
        "Cross(m)",
        "Scale ratio",
        "Huber clip",
        "Free APE fixed(m)",
        "Free APE free-scale(m)",
        "Rot(deg)",
        "chi2 final/init",
        "Point RMSE aligned(m)",
        "Line dir(rad)",
        "Line dist(m)",
        "OK",
    ]
    rows = []
    for e in entries:
        rows.append(
            [
                e["name"],
                FEATURE_LABELS.get(e["category"], e["category"]),
                CATEGORY_LABELS.get(e["category"], e["category"]),
                fmt(e["edges"]),
                fmt(e["iterations"]),
                e["stop_reason"] or "—",
                fmt(e["time_ms"], 1),
                fmt(e["ape"]),
                fmt(e["ape_sim"]),
                fmt(e["along"]),
                fmt(e["cross"]),
                fmt(e["scale_ratio"], 5),
                fmt(e["huber_clip"], 3),
                fmt(e["free_ape"]),
                fmt(e["free_ape_sim"]),
                fmt(e["rot"]),
                fmt(e["chi2_ratio"], 4),
                fmt(e["point_rmse_aligned"]),
                fmt(e["line_dir"]),
                fmt(e["line_dist"]),
                "yes" if e["ok"] else "no",
            ]
        )

    # The CSV is the "everything in one place" result: main metrics plus
    # diagnostic columns. The Markdown keeps them as two readable tables.
    diag_headers = [
        "Vars",
        "Graph dim",
        "Linear dim",
        "Fixed",
        "Marginalized",
        "CE calls",
        "CE/iter",
    ]
    csv_headers = headers + diag_headers
    csv_rows = []
    for e, row in zip(entries, rows):
        diag = [
            fmt(e["num_vertices"]),
            fmt(e["graph_dimension"]),
            fmt(e["linear_system_dim"]),
            fmt(e["num_fixed"]),
            fmt(e["num_marginalized"]),
            fmt(e["compute_error_calls"]),
            fmt(e["ce_per_iter"], 1),
        ]
        csv_rows.append(row + diag)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "comparison.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(csv_headers)
        writer.writerows(csv_rows)

    lines = ["# Method comparison", "", "| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")

    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n")
    return headers, rows, lines


def write_diagnostics_table(entries, out_dir):
    headers = [
        "Method",
        "Feature",
        "Type",
        "Vars",
        "Graph dim",
        "Linear dim",
        "Fixed",
        "Marginalized",
        "Edges",
        "Converged",
        "Last rel change",
        "Huber clip",
        "Scale ratio",
        "CE calls",
        "CE/iter",
    ]
    rows = []
    for e in entries:
        rows.append(
            [
                e["name"],
                FEATURE_LABELS.get(e["category"], e["category"]),
                CATEGORY_LABELS.get(e["category"], e["category"]),
                fmt(e["num_vertices"]),
                fmt(e["graph_dimension"]),
                fmt(e["linear_system_dim"]),
                fmt(e["num_fixed"]),
                fmt(e["num_marginalized"]),
                fmt(e["edges"]),
                "yes" if e["converged"] else "no",
                fmt(e["last_rel"], 3),
                fmt(e["huber_clip"], 3),
                fmt(e["scale_ratio"], 5),
                fmt(e["compute_error_calls"]),
                fmt(e["ce_per_iter"], 1),
            ]
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "comparison_diagnostics.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)

    lines = ["## Diagnostics", "", "| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return headers, rows, lines


def bar_panel(ax, entries, key, title, ylabel, log=False):
    finite = [(e, e[key]) for e in entries if is_finite_number(e[key])]
    if not finite:
        ax.set_visible(False)
        return
    names = [e["name"] for e, _ in finite]
    values = [v for _, v in finite]
    colors = [CATEGORY_COLORS.get(e["category"], "#777777") for e, _ in finite]
    x = np.arange(len(finite))
    bars = ax.bar(x, values, color=colors, edgecolor="black", linewidth=0.6)
    if log:
        ax.set_yscale("log")
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3g}",
            ha="center",
            va="bottom",
            fontsize=7,
        )


def grouped_bar_panel(ax, entries, keys, labels, title, ylabel, colors=None):
    finite = [e for e in entries if all(is_finite_number(e[k]) for k in keys)]
    if not finite:
        ax.set_visible(False)
        return
    names = [e["name"] for e in finite]
    x = np.arange(len(finite))
    width = 0.8 / len(keys)
    for i, (key, label) in enumerate(zip(keys, labels)):
        values = [e[key] for e in finite]
        offset = (i - (len(keys) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            values,
            width,
            label=label,
            color=(colors[i] if colors else None),
            edgecolor="black",
            linewidth=0.5,
        )
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)


def _write_group_dashboard(entries, path, title, mode):
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    grouped_bar_panel(
        axes[0, 0],
        entries,
        ["ape", "ape_sim"],
        ["fixed gauge", "scale free"],
        "(a) APE: fixed gauge vs scale free",
        "APE (m)",
        colors=["#555555", "#2E86AB"],
    )
    bar_panel(axes[0, 1], entries, "ape_sim",
              "(b) scale-free APE (shape)", "APE (m)")
    bar_panel(axes[0, 2], entries, "rot", "(c) rotation error", "deg")
    times = [
        e["time_ms"]
        for e in entries
        if is_finite_number(e["time_ms"]) and e["time_ms"] > 0
    ]
    time_log = bool(times) and max(times) / min(times) > 20.0
    bar_panel(axes[0, 3], entries, "time_ms", "(d) runtime", "ms", log=time_log)

    if mode == "point":
        bar_panel(axes[1, 0], entries, "point_rmse_aligned",
                  "(e) point RMSE (aligned)", "m")
        bar_panel(axes[1, 1], entries, "compute_error_calls",
                  "(f) computeError calls", "calls")
        grouped_bar_panel(
            axes[1, 2],
            entries,
            ["graph_dimension", "linear_system_dim"],
            ["graph dimension", "solved linear system"],
            "(g) graph vs solved dimension",
            "dimension",
            colors=["#555555", "#2E86AB"],
        )
        bar_panel(axes[1, 3], entries, "ce_per_iter",
                  "(h) computeError calls / iteration", "calls / iter")
    elif mode == "line":
        bar_panel(axes[1, 0], entries, "line_dir",
                  "(e) line direction error", "rad")
        bar_panel(axes[1, 1], entries, "line_dist",
                  "(f) line distance error", "m")
        bar_panel(axes[1, 2], entries, "compute_error_calls",
                  "(g) computeError calls", "calls")
        grouped_bar_panel(
            axes[1, 3],
            entries,
            ["graph_dimension", "linear_system_dim"],
            ["graph dimension", "solved linear system"],
            "(h) graph vs solved dimension",
            "dimension",
            colors=["#555555", "#2E86AB"],
        )
    else:  # fusion: both point and line metrics
        bar_panel(axes[1, 0], entries, "point_rmse_aligned",
                  "(e) point RMSE (aligned)", "m")
        bar_panel(axes[1, 1], entries, "line_dir",
                  "(f) line direction error", "rad")
        bar_panel(axes[1, 2], entries, "line_dist",
                  "(g) line distance error", "m")
        grouped_bar_panel(
            axes[1, 3],
            entries,
            ["graph_dimension", "linear_system_dim"],
            ["graph dimension", "solved linear system"],
            "(h) graph vs solved dimension",
            "dimension",
            colors=["#555555", "#6C4AB6"],
        )

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _write_efficiency_scatter(entries, path, title):
    pairs = [
        (e["time_ms"], e["free_ape_sim"], e)
        for e in entries
        if is_finite_number(e["time_ms"])
        and e["time_ms"] > 0
        and is_finite_number(e["free_ape_sim"])
    ]
    if not pairs:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for time_ms, free_ape, e in pairs:
        ax.scatter(time_ms, free_ape, s=90,
                   color=CATEGORY_COLORS.get(e["category"], "#777777"),
                   edgecolors="black")
        ax.annotate(e["name"], (time_ms, free_ape),
                    textcoords="offset points", xytext=(6, 5), fontsize=8)
    times = [p[0] for p in pairs]
    if times and max(times) / min(times) > 20.0:
        ax.set_xscale("log")
    ax.set_xlabel("runtime (ms)")
    ax.set_ylabel("free-frame scale-free APE (m)")
    ax.set_title(title, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.margins(x=0.25, y=0.18)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_group_plots(entries, out_dir):
    if not HAS_MPL or not entries:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    point_entries = [
        e
        for e in entries
        if e["category"] in ("initial", "point_ba", "pose_point")
    ]
    line_entries = [
        e
        for e in entries
        if e["category"] in ("initial", "line_ba", "pose_line")
    ]
    fusion_entries = [
        e for e in entries if e["category"] in ("initial", "fusion")
    ]
    if point_entries:
        _write_group_dashboard(
            point_entries,
            out_dir / "comparison_point.png",
            "Point methods comparison",
            mode="point",
        )
        _write_efficiency_scatter(
            point_entries,
            out_dir / "comparison_point_efficiency.png",
            "Point efficiency vs accuracy",
        )
    if line_entries:
        _write_group_dashboard(
            line_entries,
            out_dir / "comparison_line.png",
            "Line methods comparison",
            mode="line",
        )
        _write_efficiency_scatter(
            line_entries,
            out_dir / "comparison_line_efficiency.png",
            "Line efficiency vs accuracy",
        )
    if fusion_entries:
        _write_group_dashboard(
            fusion_entries,
            out_dir / "comparison_fusion.png",
            "Point-line fusion comparison",
            mode="fusion",
        )
        _write_efficiency_scatter(
            fusion_entries,
            out_dir / "comparison_fusion_efficiency.png",
            "Fusion efficiency vs accuracy",
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results",
                        help="results root directory (default: results)")
    parser.add_argument("--out", default="results/comparison",
                        help="output directory (default: results/comparison)")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    results_dir = Path(args.results)
    out_dir = Path(args.out)
    entries = discover(results_dir)
    if not entries:
        raise SystemExit(f"no summary.txt found under {results_dir}")
    entries = make_initial_entry(entries)

    _, _, main_lines = write_table(entries, out_dir)
    _, _, diag_lines = write_diagnostics_table(entries, out_dir)
    with open(out_dir / "comparison.md", "a") as handle:
        handle.write("\n" + "\n".join(diag_lines) + "\n")

    print("\n".join(main_lines))
    print()
    print("\n".join(diag_lines))
    if not args.no_plot:
        write_group_plots(entries, out_dir)
    print(f"\n结果已保存到 {out_dir}")


if __name__ == "__main__":
    main()
