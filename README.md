# UQSGS v2 Task Scheduling in Fog Computing

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/GUI-Tkinter-FFB347?style=for-the-badge" alt="Tkinter GUI">
  <img src="https://img.shields.io/badge/Focus-Fog%20Computing-00C9A7?style=for-the-badge" alt="Fog Computing">
  <img src="https://img.shields.io/badge/Algorithms-6%20Schedulers-7C5CFC?style=for-the-badge" alt="Algorithms">
</p>

<p align="center">
  A visually rich mini-project that simulates <b>task scheduling in fog computing</b> using
  classical baselines, game-theoretic bidding, and a hybrid <b>UQSGS v2</b> scheduler.
</p>

---

## Overview

This project explores how computational tasks can be distributed across fog nodes with different capacities while balancing:

- completion time
- load distribution
- SLA violations
- energy and execution cost
- convergence behavior across scheduling strategies

The application includes a premium-style **Tkinter desktop GUI**, a **parallel multi-algorithm comparison engine**, a **game theory scheduling mode with Nash equilibrium analysis**, and a **report generator** that exports tables and research graphs.

## Key Features

- Interactive desktop simulator built with `Tkinter` and embedded `matplotlib` charts
- Random fog-node and task generation for repeatable experiments
- Side-by-side benchmarking of six scheduling algorithms
- UQSGS v2 scheduler with quantum-inspired search and Stackelberg-style pricing
- Reverse-auction game theory module with convergence and Nash equilibrium checks
- Automatic graph/table generation for mini-project reports and research presentation
- Pre-generated figures and tables included inside `research_graphs/`

## Algorithms Included

| Algorithm | Purpose |
| --- | --- |
| `FCFS` | First-Come-First-Served baseline |
| `Greedy` | Priority-aware greedy scheduler |
| `PSO` | Particle Swarm Optimization baseline |
| `QIEA` | Quantum-Inspired Evolutionary Algorithm |
| `Stackelberg` | Leader-follower pricing strategy |
| `UQSGSv2` | Hybrid quantum-inspired fog scheduler used as the main model |

## Visual Preview

<p align="center">
  <img src="research_graphs/figures/new_fig1_fitness_comparison.png" width="48%" alt="Fitness comparison">
  <img src="research_graphs/figures/new_fig8_sla_validation.png" width="48%" alt="SLA validation">
</p>
<p align="center">
  <img src="research_graphs/figures/new_fig6_convergence.png" width="48%" alt="Convergence graph">
  <img src="research_graphs/figures/new_fig10_radar_comparison.png" width="48%" alt="Radar comparison">
</p>

## Project Structure

```text
miniproject/
├── main.py                 # Entry point for the desktop app
├── gui.py                  # Tkinter interface and dashboards
├── fog_nodes.py            # Fog node and environment models
├── tasks.py                # Task model and random task generator
├── scheduler.py            # Main scheduling suite and benchmark runner
├── game_theory.py          # Reverse-auction + Nash equilibrium scheduler
├── generate_graphs.py      # Batch graph/table generator
├── requirements.txt        # Project dependencies
├── graphs/                 # Exported chart assets
└── research_graphs/        # Report-ready figures and tables
```

## Tech Stack

- `Python`
- `Tkinter`
- `NumPy`
- `Matplotlib`
- `concurrent.futures` for parallel algorithm evaluation

## Getting Started

### 1. Clone the project

```bash
git clone <your-repo-url>
cd miniproject
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate it

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the App

Launch the desktop simulator:

```bash
python main.py
```

From the GUI, you can:

- configure the number of nodes and tasks
- generate workloads
- run algorithm comparisons
- inspect dashboards and charts
- open the game theory tab for Nash-equilibrium analysis

## Generate Research Graphs

To reproduce the tables and figures:

```bash
python generate_graphs.py
```

This creates or refreshes outputs inside:

- `research_graphs/tables/`
- `research_graphs/figures/`

## Existing Outputs

The repository already contains:

- comparison tables in `research_graphs/tables/`
- chart exports in `research_graphs/figures/`
- additional legacy graph exports in `graphs/`

That makes the project ready for:

- GitHub submission
- mini-project demonstrations
- viva presentations
- report screenshots and result discussion

## Notes

- The codebase uses modern Python type hints, so `Python 3.10+` is recommended.
- The GUI uses `Tkinter`, which is usually bundled with standard Python installations.
- The report generator uses a non-interactive matplotlib backend, so it can export figures without opening the GUI.

## Why This Project Stands Out

Instead of showing only one scheduling approach, this project combines:

- an interactive simulation interface
- multiple baseline algorithms for fair comparison
- optimization-driven scheduling
- game-theoretic equilibrium analysis
- publication-style charts for result interpretation

That makes it useful both as a **working software demo** and as a **research-style academic project**.

## Author

Mini Project Team  
B.Tech CSE - Fog Computing & Scheduling

---

<p align="center">
  Built for simulation, comparison, and presentation-ready fog scheduling research.
</p>
