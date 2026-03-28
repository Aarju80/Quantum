"""
generate_graphs.py — Full Report Generator
==========================================

Generates tables and graphs for all scheduling algorithms:

- FCFS
- Greedy
- PSO
- QIEA
- Stackelberg
- UQSGSv2

Outputs:
- CSV tables
- Markdown summary table
- Base-scenario comparison graphs
- SLA validation graphs for tight, mixed, and loose deadlines
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fog_nodes import FogEnvironment
from scheduler import (
    ALGORITHM_ORDER,
    prepare_tasks_for_environment,
    run_parallel_algorithms,
    run_sla_validation_suite,
)
from tasks import TaskGenerator

SEED = 42
OUT_DIR = Path(__file__).resolve().parent / "research_graphs"
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
DPI = 180

BG = "white"
FG = "#111111"
GRID = "#d6d6d6"
CARD = "#f5f5f5"
PALETTE = {
    "FCFS": "#1f77b4",
    "Greedy": "#2ca02c",
    "PSO": "#ff7f0e",
    "QIEA": "#9467bd",
    "Stackelberg": "#d62728",
    "UQSGSv2": "#17becf",
}

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": "#888888",
    "axes.labelcolor": FG,
    "xtick.color": FG,
    "ytick.color": FG,
    "text.color": FG,
    "grid.color": GRID,
    "grid.alpha": 0.8,
    "legend.facecolor": BG,
    "legend.edgecolor": "#aaaaaa",
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def ensure_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def build_base_scenario(
    num_nodes: int = 10,
    cap_range: tuple[float, float] = (50.0, 150.0),
    num_tasks: int = 30,
    task_range: tuple[float, float] = (5.0, 30.0),
    deadline_profile: str = "mixed",
    seed: int = SEED,
) -> tuple[FogEnvironment, list]:
    env = FogEnvironment(num_nodes=num_nodes, capacity_range=cap_range)
    tasks = TaskGenerator(num_tasks=num_tasks, size_range=task_range).generate()
    prepare_tasks_for_environment(tasks, env, deadline_profile=deadline_profile, seed=seed)
    return env, tasks


def save_figure(fig: plt.Figure, name: str) -> Path:
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  saved figure: {path}")
    return path


def collect_rows(results: Dict[str, Dict]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for algo in ALGORITHM_ORDER:
        stats = results[algo]["stats"]
        rows.append({
            "algorithm": algo,
            "best_fitness": round(stats["best_fitness"], 6),
            "sla_violation_rate": round(stats["sla_violation_rate"], 6),
            "sla_violations": int(stats["sla_violations"]),
            "makespan": round(stats["makespan"], 6),
            "energy": round(stats["energy"], 6),
            "cost": round(stats["cost"], 6),
            "load_std_dev": round(stats["load_std_dev"], 6),
            "avg_load_pct": round(stats["avg_load_pct"], 6),
            "completion_mean": round(stats["completion_mean"], 6),
            "completion_p95": round(stats["completion_p95"], 6),
            "completion_max": round(stats["completion_max"], 6),
            "game_penalty": round(stats["game_penalty"], 6),
            "time_sec": round(stats["time"], 6),
        })
    return rows


def write_csv_table(rows: List[Dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  saved table: {path}")


def write_markdown_summary(rows: List[Dict[str, object]], path: Path) -> None:
    headers = list(rows[0].keys())
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  saved table: {path}")


def write_assignment_table(results: Dict[str, Dict], path: Path) -> None:
    fieldnames = [
        "algorithm", "task_id", "task_size", "assigned_node",
        "completion_time", "deadline", "sla_violated",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for algo in ALGORITHM_ORDER:
            for entry in results[algo]["assignment_log"]:
                writer.writerow({
                    "algorithm": algo,
                    "task_id": entry["task_id"],
                    "task_size": entry["task_size"],
                    "assigned_node": entry["assigned_node"],
                    "completion_time": round(entry["completion_time"], 6),
                    "deadline": round(entry["deadline"], 6),
                    "sla_violated": entry["sla_violated"],
                })
    print(f"  saved table: {path}")


def fig1_fitness_comparison(results: Dict[str, Dict]) -> Path:
    names = ALGORITHM_ORDER
    vals = [results[name]["stats"]["best_fitness"] for name in names]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, vals, color=[PALETTE[n] for n in names], zorder=2)
    ax.set_title("Fig 1 — Best Fitness Comparison", fontweight="bold", pad=12)
    ax.set_ylabel("Best Fitness")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}",
                ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    return save_figure(fig, "fig1_fitness_comparison")


def fig2_sla_violations(results: Dict[str, Dict]) -> Path:
    names = ALGORITHM_ORDER
    rates = [results[name]["stats"]["sla_violation_rate"] * 100 for name in names]
    viols = [results[name]["stats"]["sla_violations"] for name in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Fig 2 — SLA Comparison", fontweight="bold", fontsize=13)

    ax1.bar(names, rates, color=[PALETTE[n] for n in names], zorder=2)
    ax1.set_title("SLA Violation Rate (%)")
    ax1.set_ylabel("Percent")
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)

    ax2.bar(names, viols, color=[PALETTE[n] for n in names], zorder=2)
    ax2.set_title("Number of Violated Tasks")
    ax2.set_ylabel("Violations")
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    return save_figure(fig, "fig2_sla_violations")


def fig3_completion_distribution(results: Dict[str, Dict]) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.set_title("Fig 3 — Completion Time Distribution", fontweight="bold", pad=12)

    data = [results[name]["stats"]["completion_p95"] for name in ALGORITHM_ORDER]
    means = [results[name]["stats"]["completion_mean"] for name in ALGORITHM_ORDER]
    x = np.arange(len(ALGORITHM_ORDER))
    ax.bar(x - 0.18, means, width=0.36, color="#8ecae6", label="Mean Completion", zorder=2)
    ax.bar(x + 0.18, data, width=0.36, color="#fb8500", label="P95 Completion", zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(ALGORITHM_ORDER)
    ax.set_ylabel("Time")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend()

    fig.tight_layout()
    return save_figure(fig, "fig3_completion_distribution")


def fig4_runtime_and_cost(results: Dict[str, Dict]) -> Path:
    names = ALGORITHM_ORDER
    runtime = [results[name]["stats"]["time"] for name in names]
    cost = [results[name]["stats"]["cost"] for name in names]

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()
    x = np.arange(len(names))

    b1 = ax1.bar(x - 0.2, runtime, width=0.4, color="#6a4c93", label="Runtime (s)", zorder=2)
    b2 = ax2.bar(x + 0.2, cost, width=0.4, color="#1982c4", label="Cost", zorder=2, alpha=0.75)

    ax1.set_title("Fig 4 — Runtime and Cost", fontweight="bold", pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylabel("Runtime (s)")
    ax2.set_ylabel("Cost")
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)

    handles = [b1, b2]
    labels = ["Runtime (s)", "Cost"]
    ax1.legend(handles, labels, loc="upper right")

    fig.tight_layout()
    return save_figure(fig, "fig4_runtime_and_cost")


def fig5_load_balance(results: Dict[str, Dict]) -> Path:
    names = ALGORITHM_ORDER
    avg_usage = [results[name]["stats"]["avg_load_pct"] for name in names]
    std_dev = [results[name]["stats"]["load_std_dev"] for name in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Fig 5 — Load Balance Metrics", fontweight="bold", fontsize=13)

    ax1.bar(names, avg_usage, color=[PALETTE[n] for n in names], zorder=2)
    ax1.set_title("Average Node Usage (%)")
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)

    ax2.bar(names, std_dev, color=[PALETTE[n] for n in names], zorder=2)
    ax2.set_title("Load Standard Deviation (%)")
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    return save_figure(fig, "fig5_load_balance")


def fig6_convergence(results: Dict[str, Dict]) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.set_title("Fig 6 — Iteration Convergence", fontweight="bold", pad=12)

    for name in ALGORITHM_ORDER:
        conv = results[name]["convergence"]
        if conv:
            ax.plot(range(1, len(conv) + 1), conv, label=name, linewidth=1.8, color=PALETTE[name])

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best Fitness")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, fontsize=8)

    fig.tight_layout()
    return save_figure(fig, "fig6_convergence")


def fig7_task_assignments(results: Dict[str, Dict]) -> Path:
    names = ALGORITHM_ORDER
    counts = []
    node_ids = [f"N{n.node_id}" for n in results["UQSGSv2"]["environment"].nodes]
    for name in names:
        counts.append([len(node.assigned_tasks) for node in results[name]["environment"].nodes])

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle("Fig 7 — Tasks Assigned Per Node", fontweight="bold", fontsize=13)
    for ax, name, vals in zip(axes.flatten(), names, counts):
        ax.bar(node_ids, vals, color=PALETTE[name], zorder=2)
        ax.set_title(name)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    fig.tight_layout()
    return save_figure(fig, "fig7_tasks_per_node")


def fig8_sla_validation(suite: Dict[str, Dict[str, Dict]]) -> Path:
    profiles = ["tight", "mixed", "loose"]
    x = np.arange(len(profiles))
    width = 0.12

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_title("Fig 8 — SLA Validation Across Deadline Profiles", fontweight="bold", pad=12)

    for idx, algo in enumerate(ALGORITHM_ORDER):
        vals = [suite[profile][algo]["stats"]["sla_violation_rate"] * 100 for profile in profiles]
        ax.bar(x + (idx - 2.5) * width, vals, width=width, label=algo, color=PALETTE[algo], zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels([p.title() for p in profiles])
    ax.set_ylabel("SLA Violation Rate (%)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, fontsize=8)

    fig.tight_layout()
    return save_figure(fig, "fig8_sla_validation")


def fig9_profile_makespan(suite: Dict[str, Dict[str, Dict]]) -> Path:
    profiles = ["tight", "mixed", "loose"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.set_title("Fig 9 — Makespan by Deadline Profile", fontweight="bold", pad=12)

    for algo in ALGORITHM_ORDER:
        vals = [suite[p][algo]["stats"]["makespan"] for p in profiles]
        ax.plot(profiles, vals, marker="o", linewidth=1.8, label=algo, color=PALETTE[algo])

    ax.set_ylabel("Makespan")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, fontsize=8)

    fig.tight_layout()
    return save_figure(fig, "fig9_profile_makespan")


def fig10_radar(results: Dict[str, Dict]) -> Path:
    categories = ["Fitness", "SLA", "Balance", "Runtime", "Completion"]
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    fitness_max = max(results[a]["stats"]["best_fitness"] for a in ALGORITHM_ORDER)
    sla_max = max(results[a]["stats"]["sla_violation_rate"] for a in ALGORITHM_ORDER)
    runtime_max = max(results[a]["stats"]["time"] for a in ALGORITHM_ORDER)
    comp_max = max(results[a]["stats"]["completion_p95"] for a in ALGORITHM_ORDER)
    balance_max = max(results[a]["stats"]["load_std_dev"] for a in ALGORITHM_ORDER)

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    ax.set_title("Fig 10 — Algorithm Radar Comparison", fontweight="bold", pad=20)

    for algo in ALGORITHM_ORDER:
        stats = results[algo]["stats"]
        vals = [
            1.0 - stats["best_fitness"] / max(fitness_max, 1e-9),
            1.0 - stats["sla_violation_rate"] / max(sla_max, 1e-9) if sla_max > 0 else 1.0,
            1.0 - stats["load_std_dev"] / max(balance_max, 1e-9) if balance_max > 0 else 1.0,
            1.0 - stats["time"] / max(runtime_max, 1e-9),
            1.0 - stats["completion_p95"] / max(comp_max, 1e-9) if comp_max > 0 else 1.0,
        ]
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=1.8, label=algo, color=PALETTE[algo])
        ax.fill(angles, vals, alpha=0.08, color=PALETTE[algo])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"])
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=8)

    fig.tight_layout()
    return save_figure(fig, "fig10_radar_comparison")


def generate_all() -> None:
    ensure_dirs()

    env, tasks = build_base_scenario()
    results = run_parallel_algorithms(env, tasks, n_individuals=24, max_iter=50, seed=SEED)
    suite = run_sla_validation_suite(env, tasks, n_individuals=20, max_iter=35, seed=SEED)

    base_rows = collect_rows(results)
    write_csv_table(base_rows, TABLE_DIR / "base_comparison.csv")
    write_markdown_summary(base_rows, TABLE_DIR / "base_comparison.md")
    write_assignment_table(results, TABLE_DIR / "base_assignments.csv")

    validation_rows = []
    for profile in ["tight", "mixed", "loose"]:
        for algo in ALGORITHM_ORDER:
            stats = suite[profile][algo]["stats"]
            validation_rows.append({
                "profile": profile,
                "algorithm": algo,
                "sla_violation_rate": round(stats["sla_violation_rate"], 6),
                "sla_violations": int(stats["sla_violations"]),
                "makespan": round(stats["makespan"], 6),
                "completion_p95": round(stats["completion_p95"], 6),
                "best_fitness": round(stats["best_fitness"], 6),
            })
    write_csv_table(validation_rows, TABLE_DIR / "sla_validation.csv")

    fig1_fitness_comparison(results)
    fig2_sla_violations(results)
    fig3_completion_distribution(results)
    fig4_runtime_and_cost(results)
    fig5_load_balance(results)
    fig6_convergence(results)
    fig7_task_assignments(results)
    fig8_sla_validation(suite)
    fig9_profile_makespan(suite)
    fig10_radar(results)


def main() -> None:
    print("=" * 60)
    print("Full Scheduling Report Generator")
    print("=" * 60)
    print(f"Output directory: {OUT_DIR}")
    generate_all()
    print("Done.")


if __name__ == "__main__":
    main()
