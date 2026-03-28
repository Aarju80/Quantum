"""
scheduler.py — Multi-Algorithm Fog Scheduling Suite
===================================================
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from fog_nodes import FogEnvironment, FogNode
from tasks import Task

ALGORITHM_ORDER = ["FCFS", "Greedy", "PSO", "QIEA", "Stackelberg", "UQSGSv2"]
DEADLINE_PROFILES: Dict[str, Tuple[float, float]] = {
    "tight": (0.8, 1.0),
    "mixed": (0.8, 2.0),
    "loose": (1.5, 2.0),
}


@dataclass
class _UQTask:
    id: int
    workload: float
    deadline: float
    priority: float
    data_size: float
    required_memory: float


@dataclass
class _UQFogNode:
    id: int
    cpu_capacity: float
    memory: float
    bandwidth: float
    energy_idle: float
    energy_peak: float
    price_per_mips: float


@dataclass
class _UQEnvironment:
    tasks: List[_UQTask]
    nodes: List[_UQFogNode]
    n_tasks: int
    n_nodes: int


def clone_environment(environment: FogEnvironment) -> FogEnvironment:
    """Clone a FogEnvironment while preserving node capacities."""
    env = FogEnvironment(num_nodes=max(len(environment.nodes), 1), capacity_range=(1.0, 2.0))
    env.nodes = [
        FogNode(node_id=node.node_id, total_capacity=node.total_capacity)
        for node in environment.nodes
    ]
    return env


def clone_tasks(tasks: List[Task]) -> List[Task]:
    """Clone tasks including deadlines and SLA metadata."""
    return [
        Task(
            task_id=task.task_id,
            task_size=task.task_size,
            assigned_node=task.assigned_node,
            deadline=task.deadline,
            priority=task.priority,
            data_size=task.data_size,
            required_memory=task.required_memory,
            completion_time=task.completion_time,
            sla_violated=task.sla_violated,
        )
        for task in tasks
    ]


def prepare_tasks_for_environment(
    tasks: List[Task],
    environment: FogEnvironment,
    deadline_profile: str = "mixed",
    seed: int = 42,
) -> List[Task]:
    """Attach realistic deadlines and task metadata for the given environment."""
    profile = DEADLINE_PROFILES.get(deadline_profile, DEADLINE_PROFILES["mixed"])
    rng = np.random.default_rng(seed)
    cpu_mean = float(np.mean([node.total_capacity for node in environment.nodes])) if environment.nodes else 1.0

    for task in tasks:
        base_exec = task.task_size / max(cpu_mean, 1e-9)
        factor = float(rng.uniform(profile[0], profile[1]))
        task.deadline = round(base_exec * factor, 4)
        task.priority = round(float(rng.uniform(0.3, 1.0)), 4)
        task.data_size = round(float(max(1.0, task.task_size * rng.uniform(0.25, 0.85))), 4)
        task.required_memory = round(float(max(64.0, task.task_size * rng.uniform(8.0, 24.0))), 4)
        task.assigned_node = None
        task.completion_time = 0.0
        task.sla_violated = False

    return tasks


def _build_uq_environment(environment: FogEnvironment, tasks: List[Task]) -> _UQEnvironment:
    """Map project models to the richer optimizer environment."""
    capacities = [node.total_capacity for node in environment.nodes]
    avg_capacity = float(np.mean(capacities)) if capacities else 1.0

    uq_tasks = [
        _UQTask(
            id=task.task_id,
            workload=float(task.task_size),
            deadline=float(task.deadline),
            priority=float(task.priority),
            data_size=float(task.data_size),
            required_memory=float(task.required_memory),
        )
        for task in tasks
    ]

    uq_nodes = []
    for node in environment.nodes:
        cap_scale = node.total_capacity / max(avg_capacity, 1.0)
        uq_nodes.append(
            _UQFogNode(
                id=node.node_id - 1,
                cpu_capacity=float(node.total_capacity),
                memory=float(max(512.0, node.total_capacity * 32.0)),
                bandwidth=float(max(10.0, node.total_capacity * 0.35)),
                energy_idle=float(10.0 + cap_scale * 4.0),
                energy_peak=float(70.0 + cap_scale * 25.0),
                price_per_mips=float(0.0015 + cap_scale * 0.0025),
            )
        )

    return _UQEnvironment(tasks=uq_tasks, nodes=uq_nodes, n_tasks=len(uq_tasks), n_nodes=len(uq_nodes))


def _compute_schedule_metrics(assignment: np.ndarray, env: _UQEnvironment) -> Dict[str, Any]:
    """Evaluate an assignment with a shared FIFO execution model."""
    node_queued_workload = np.zeros(env.n_nodes, dtype=float)
    node_completion = np.zeros(env.n_nodes, dtype=float)
    node_energy = np.zeros(env.n_nodes, dtype=float)
    node_cost = np.zeros(env.n_nodes, dtype=float)
    node_load = np.zeros(env.n_nodes, dtype=float)

    completion_times: List[float] = []
    violations = 0
    details: List[Dict[str, Any]] = []

    for task_idx, task in enumerate(env.tasks):
        node_idx = int(assignment[task_idx])
        node = env.nodes[node_idx]

        start_time = node_queued_workload[node_idx] / max(node.cpu_capacity, 1e-9)
        exec_time = task.workload / max(node.cpu_capacity, 1e-9)
        completion_time = start_time + exec_time

        node_queued_workload[node_idx] += task.workload
        node_completion[node_idx] = completion_time
        node_load[node_idx] += task.workload
        node_energy[node_idx] += node.energy_peak * exec_time + node.energy_idle * start_time * 0.05
        node_cost[node_idx] += task.workload * node.price_per_mips

        violated = completion_time > task.deadline
        if violated:
            violations += 1

        completion_times.append(float(completion_time))
        details.append(
            {
                "task_id": task.id,
                "node_idx": node_idx,
                "start_time": float(start_time),
                "exec_time": float(exec_time),
                "completion_time": float(completion_time),
                "deadline": float(task.deadline),
                "sla_violated": bool(violated),
            }
        )

    capacities = np.array([node.cpu_capacity for node in env.nodes], dtype=float)
    loads = np.divide(node_load, np.maximum(capacities, 1e-9))
    comp = np.array(completion_times, dtype=float) if completion_times else np.array([0.0], dtype=float)

    return {
        "makespan": float(np.max(node_completion)) if len(node_completion) else 0.0,
        "energy": float(np.sum(node_energy)),
        "cost": float(np.sum(node_cost)),
        "sla_violation_rate": float(violations / max(env.n_tasks, 1)),
        "sla_violations": int(violations),
        "load_balance_index": float(1.0 / (1.0 + float(np.std(loads)))) if len(loads) else 1.0,
        "node_loads": node_load.tolist(),
        "node_completions": node_completion.tolist(),
        "completion_times": completion_times,
        "completion_mean": float(np.mean(comp)),
        "completion_min": float(np.min(comp)),
        "completion_max": float(np.max(comp)),
        "completion_p95": float(np.percentile(comp, 95)),
        "task_details": details,
    }


def _compute_game_penalty(assignment: np.ndarray, prices: np.ndarray, env: _UQEnvironment) -> float:
    """Penalty term for Stackelberg-style coordination."""
    eps = 1e-6
    grad_sq = 0.0

    for task in env.tasks:
        grad_sq += task.workload ** 2

    for node_idx, node in enumerate(env.nodes):
        tasks_on_node = [
            task for task_i, task in enumerate(env.tasks)
            if int(assignment[task_i]) == node_idx
        ]
        if not tasks_on_node:
            continue

        total_workload = sum(task.workload for task in tasks_on_node)
        grad_price = (
            total_workload
            - 2.0 * prices[node_idx] * total_workload / (node.price_per_mips * 1000.0 + eps)
        )
        grad_sq += grad_price ** 2

    return float(grad_sq / max(env.n_tasks + env.n_nodes, 1))


def _fitness_v2(
    assignment: np.ndarray,
    prices: np.ndarray,
    env: _UQEnvironment,
    weights: Tuple[float, float, float, float, float] = (0.30, 0.20, 0.20, 0.20, 0.10),
    norm_makespan: Optional[float] = None,
    norm_energy: Optional[float] = None,
    norm_cost: Optional[float] = None,
    norm_penalty: Optional[float] = None,
) -> Tuple[float, Dict[str, Any], float]:
    """Shared multi-objective fitness."""
    metrics = _compute_schedule_metrics(assignment, env)
    penalty = _compute_game_penalty(assignment, prices, env)

    if norm_makespan is None:
        norm_makespan = max(1.0, env.n_tasks / max(env.n_nodes, 1))
    if norm_energy is None:
        norm_energy = max(100.0, env.n_tasks * 10.0)
    if norm_cost is None:
        norm_cost = max(10.0, env.n_tasks * 0.5)
    if norm_penalty is None:
        norm_penalty = max(1.0, env.n_tasks * env.n_nodes * 1e4)

    w1, w2, w3, w4, w5 = weights
    fit = (
        w1 * float(metrics["makespan"]) / norm_makespan
        + w2 * float(metrics["energy"]) / norm_energy
        + w3 * float(metrics["cost"]) / norm_cost
        + w4 * penalty / norm_penalty
        + w5 * float(metrics["sla_violation_rate"])
    )
    return float(fit), metrics, float(penalty)


def _apply_assignment(
    environment: FogEnvironment,
    tasks: List[Task],
    assignment: np.ndarray,
    metrics: Dict[str, Any],
    prices: Optional[np.ndarray] = None,
    fitness: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Write assignment results back into the project model."""
    environment.reset_all()
    details_by_task = {detail["task_id"]: detail for detail in metrics["task_details"]}
    assignment_log: List[Dict[str, Any]] = []

    for task_idx, task in enumerate(tasks):
        node_index = int(assignment[task_idx])
        node = environment.nodes[node_index]
        node.assign_task(task.task_id, task.task_size)
        task.assigned_node = node.node_id

        detail = details_by_task[task.task_id]
        task.completion_time = float(detail["completion_time"])
        task.sla_violated = bool(detail["sla_violated"])

        entry: Dict[str, Any] = {
            "task_id": task.task_id,
            "task_size": task.task_size,
            "assigned_node": node.node_id,
            "completion_time": task.completion_time,
            "deadline": task.deadline,
            "sla_violated": task.sla_violated,
        }
        if prices is not None:
            entry["prices"] = {
                environment.nodes[i].node_id: round(float(prices[i]), 6)
                for i in range(len(environment.nodes))
            }
        if fitness is not None:
            entry["fitness"] = round(float(fitness), 6)
        assignment_log.append(entry)

    return assignment_log


def _load_stats_from_environment(environment: FogEnvironment, n_tasks: int) -> Dict[str, float]:
    """Compute load-based stats from a scheduled environment."""
    load_pcts = np.array([node.load_percentage for node in environment.nodes], dtype=float)
    return {
        "total_tasks": float(n_tasks),
        "total_load": float(environment.total_load()),
        "avg_load_pct": float(np.mean(load_pcts)) if len(load_pcts) else 0.0,
        "max_load_pct": float(np.max(load_pcts)) if len(load_pcts) else 0.0,
        "min_load_pct": float(np.min(load_pcts)) if len(load_pcts) else 0.0,
        "load_std_dev": float(np.std(load_pcts)) if len(load_pcts) else 0.0,
    }


class _BaseMetaheuristic:
    """Shared helpers for all comparison algorithms."""

    def __init__(self, environment: FogEnvironment, tasks: List[Task], seed: int = 42) -> None:
        self.environment = environment
        self.tasks = tasks
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.uq_env = _build_uq_environment(environment, tasks)
        self.assignment_log: List[Dict[str, Any]] = []
        self.convergence: List[float] = []
        self.last_metrics: Dict[str, Any] = {}
        self.last_game_penalty = 0.0
        self.best_fitness = 0.0
        self.best_prices: Optional[np.ndarray] = None
        self.best_assignment: Optional[np.ndarray] = None

    def _finalize(
        self,
        assignment: np.ndarray,
        prices: np.ndarray,
        fitness: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        fit, metrics, penalty = _fitness_v2(assignment, prices, self.uq_env)
        if fitness is not None:
            fit = fitness
        self.best_assignment = assignment.copy()
        self.best_prices = prices.copy()
        self.best_fitness = float(fit)
        self.last_metrics = metrics
        self.last_game_penalty = penalty
        self.assignment_log = _apply_assignment(self.environment, self.tasks, assignment, metrics, prices, fit)
        return self.assignment_log

    def statistics(self) -> Dict[str, float]:
        stats = _load_stats_from_environment(self.environment, len(self.tasks))
        stats.update(
            {
                "best_fitness": float(self.best_fitness),
                "makespan": float(self.last_metrics.get("makespan", 0.0)),
                "energy": float(self.last_metrics.get("energy", 0.0)),
                "cost": float(self.last_metrics.get("cost", 0.0)),
                "sla_violation_rate": float(self.last_metrics.get("sla_violation_rate", 0.0)),
                "sla_violations": float(self.last_metrics.get("sla_violations", 0)),
                "load_balance_index": float(self.last_metrics.get("load_balance_index", 0.0)),
                "game_penalty": float(self.last_game_penalty),
                "completion_mean": float(self.last_metrics.get("completion_mean", 0.0)),
                "completion_min": float(self.last_metrics.get("completion_min", 0.0)),
                "completion_max": float(self.last_metrics.get("completion_max", 0.0)),
                "completion_p95": float(self.last_metrics.get("completion_p95", 0.0)),
            }
        )
        return stats


class FCFSScheduler(_BaseMetaheuristic):
    """First-Come-First-Served baseline."""

    def schedule(self) -> List[Dict[str, Any]]:
        assignment = np.zeros(self.uq_env.n_tasks, dtype=int)
        node_busy = np.zeros(self.uq_env.n_nodes, dtype=float)

        for idx, task in enumerate(self.uq_env.tasks):
            exec_times = np.array(
                [task.workload / max(node.cpu_capacity, 1e-9) for node in self.uq_env.nodes],
                dtype=float,
            )
            completion_projection = node_busy + exec_times
            node_idx = int(np.argmin(completion_projection))
            assignment[idx] = node_idx
            node_busy[node_idx] = completion_projection[node_idx]

        prices = np.array([node.price_per_mips for node in self.uq_env.nodes], dtype=float)
        self.convergence = []
        return self._finalize(assignment, prices)


class GreedyScheduler(_BaseMetaheuristic):
    """Priority-aware greedy baseline."""

    def schedule(self) -> List[Dict[str, Any]]:
        assignment = np.zeros(self.uq_env.n_tasks, dtype=int)
        node_queued_workload = np.zeros(self.uq_env.n_nodes, dtype=float)
        ordered = sorted(enumerate(self.uq_env.tasks), key=lambda item: -item[1].priority)

        for task_idx, task in ordered:
            best_node = 0
            best_value = float("inf")
            for node_idx, node in enumerate(self.uq_env.nodes):
                start_time = node_queued_workload[node_idx] / max(node.cpu_capacity, 1e-9)
                exec_time = task.workload / max(node.cpu_capacity, 1e-9)
                deadline_pressure = max(0.0, (start_time + exec_time) - task.deadline)
                value = start_time + exec_time + deadline_pressure * 2.0
                if value < best_value:
                    best_value = value
                    best_node = node_idx
            assignment[task_idx] = best_node
            node_queued_workload[best_node] += task.workload

        prices = np.array([node.price_per_mips for node in self.uq_env.nodes], dtype=float)
        self.convergence = []
        return self._finalize(assignment, prices)


class PSOScheduler(_BaseMetaheuristic):
    """Classical PSO baseline."""

    def __init__(self, environment: FogEnvironment, tasks: List[Task], n_particles: int = 30, max_iter: int = 60, seed: int = 42) -> None:
        super().__init__(environment, tasks, seed)
        self.n_particles = n_particles
        self.max_iter = max_iter

    def schedule(self) -> List[Dict[str, Any]]:
        positions = self.rng.uniform(0.0, self.uq_env.n_nodes, (self.n_particles, self.uq_env.n_tasks))
        velocities = self.rng.uniform(-1.0, 1.0, (self.n_particles, self.uq_env.n_tasks))
        pbest = positions.copy()
        pbest_fit = np.full(self.n_particles, float("inf"))
        gbest = positions[0].copy()
        gbest_fit = float("inf")
        prices = np.array([node.price_per_mips for node in self.uq_env.nodes], dtype=float)

        for _ in range(self.max_iter):
            for particle in range(self.n_particles):
                assignment = np.clip(np.floor(positions[particle]), 0, self.uq_env.n_nodes - 1).astype(int)
                fit, _, _ = _fitness_v2(assignment, prices, self.uq_env)
                if fit < pbest_fit[particle]:
                    pbest_fit[particle] = fit
                    pbest[particle] = positions[particle].copy()
                if fit < gbest_fit:
                    gbest_fit = fit
                    gbest = positions[particle].copy()

            r1 = self.rng.random((self.n_particles, self.uq_env.n_tasks))
            r2 = self.rng.random((self.n_particles, self.uq_env.n_tasks))
            velocities = np.clip(
                0.7 * velocities + 1.5 * r1 * (pbest - positions) + 1.5 * r2 * (gbest - positions),
                -2.0,
                2.0,
            )
            positions = np.clip(positions + velocities, 0.0, self.uq_env.n_nodes - 1e-6)
            self.convergence.append(float(gbest_fit))

        best_assignment = np.clip(np.floor(gbest), 0, self.uq_env.n_nodes - 1).astype(int)
        return self._finalize(best_assignment, prices, gbest_fit)


class QIEAScheduler(_BaseMetaheuristic):
    """Quantum-inspired evolutionary baseline."""

    def __init__(self, environment: FogEnvironment, tasks: List[Task], n_individuals: int = 30, max_iter: int = 60, seed: int = 42) -> None:
        super().__init__(environment, tasks, seed)
        self.n_individuals = n_individuals
        self.max_iter = max_iter

    def schedule(self) -> List[Dict[str, Any]]:
        theta = self.rng.uniform(0.0, np.pi / 2.0, (self.n_individuals, self.uq_env.n_tasks))
        best_fit = float("inf")
        best_theta = theta[0].copy()
        best_assignment = np.zeros(self.uq_env.n_tasks, dtype=int)
        prices = np.array([node.price_per_mips for node in self.uq_env.nodes], dtype=float)

        for _ in range(self.max_iter):
            iter_best_fit = float("inf")
            iter_best_theta = theta[0].copy()
            iter_best_assignment = np.zeros(self.uq_env.n_tasks, dtype=int)

            for ind in range(self.n_individuals):
                probs = np.sin(theta[ind]) ** 2
                assignment = (probs * self.uq_env.n_nodes).astype(int) % self.uq_env.n_nodes
                fit, _, _ = _fitness_v2(
                    assignment,
                    prices,
                    self.uq_env,
                    weights=(0.30, 0.20, 0.20, 0.00, 0.15),
                )
                if fit < iter_best_fit:
                    iter_best_fit = fit
                    iter_best_theta = theta[ind].copy()
                    iter_best_assignment = assignment.copy()

            if iter_best_fit < best_fit:
                best_fit = iter_best_fit
                best_theta = iter_best_theta.copy()
                best_assignment = iter_best_assignment.copy()

            delta = 0.05
            for ind in range(self.n_individuals):
                theta[ind] = np.where(
                    theta[ind] < best_theta,
                    np.minimum(theta[ind] + delta, np.pi / 2.0),
                    np.maximum(theta[ind] - delta, 0.0),
                )
                mask = self.rng.random(self.uq_env.n_tasks) < 0.05
                theta[ind][mask] = np.pi / 2.0 - theta[ind][mask]

            self.convergence.append(float(best_fit))

        return self._finalize(best_assignment, prices, best_fit)


class StackelbergScheduler(_BaseMetaheuristic):
    """Leader-follower pricing baseline."""

    def __init__(self, environment: FogEnvironment, tasks: List[Task], max_iter: int = 60, seed: int = 42) -> None:
        super().__init__(environment, tasks, seed)
        self.max_iter = max_iter

    def schedule(self) -> List[Dict[str, Any]]:
        prices = np.array(
            [node.price_per_mips * self.rng.uniform(0.9, 1.1) for node in self.uq_env.nodes],
            dtype=float,
        )
        best_fit = float("inf")
        best_assignment = np.zeros(self.uq_env.n_tasks, dtype=int)
        best_prices = prices.copy()

        for _ in range(self.max_iter):
            node_queued_workload = np.zeros(self.uq_env.n_nodes, dtype=float)
            assignment = np.zeros(self.uq_env.n_tasks, dtype=int)

            for task_idx, task in enumerate(self.uq_env.tasks):
                scores = []
                for node_idx, node in enumerate(self.uq_env.nodes):
                    start_time = node_queued_workload[node_idx] / max(node.cpu_capacity, 1e-9)
                    exec_time = task.workload / max(node.cpu_capacity, 1e-9)
                    deadline_pressure = max(0.0, (start_time + exec_time) - task.deadline)
                    score = start_time + exec_time + task.workload * prices[node_idx] * 0.01 + deadline_pressure * 2.5
                    scores.append(score)

                node_idx = int(np.argmin(scores))
                assignment[task_idx] = node_idx
                node_queued_workload[node_idx] += task.workload

            fit, _, _ = _fitness_v2(
                assignment,
                prices,
                self.uq_env,
                weights=(0.25, 0.20, 0.20, 0.20, 0.15),
            )
            if fit < best_fit:
                best_fit = fit
                best_assignment = assignment.copy()
                best_prices = prices.copy()

            for node_idx, node in enumerate(self.uq_env.nodes):
                demand = float(np.sum(assignment == node_idx)) / max(self.uq_env.n_tasks, 1)
                prices[node_idx] = np.clip(
                    prices[node_idx] * (1.02 if demand > 0.2 else 0.99),
                    node.price_per_mips * 0.5,
                    node.price_per_mips * 3.0,
                )

            self.convergence.append(float(best_fit))

        return self._finalize(best_assignment, best_prices, best_fit)


class QuantumInspiredScheduler(_BaseMetaheuristic):
    """UQSGS v2 scheduler kept under the GUI-facing name."""

    def __init__(
        self,
        environment: FogEnvironment,
        tasks: Optional[List[Task]] = None,
        n_individuals: int = 30,
        max_iter: int = 80,
        seed: int = 42,
    ) -> None:
        super().__init__(environment, tasks or [], seed)
        self.n_ind = n_individuals
        self.max_iter = max_iter
        self._elite_archive: List[Tuple[float, np.ndarray, np.ndarray]] = []

    def _measure_capacity_weighted(self, pos_vec: np.ndarray) -> np.ndarray:
        caps = np.array([node.cpu_capacity for node in self.uq_env.nodes], dtype=float)
        cap_weights = caps / max(np.sum(caps), 1e-9)
        assignment = np.zeros(len(pos_vec), dtype=int)

        for idx, pos in enumerate(pos_vec):
            dists = np.array([abs((pos % self.uq_env.n_nodes) - j) for j in range(self.uq_env.n_nodes)], dtype=float)
            probs = cap_weights * np.exp(-dists)
            probs = probs / max(np.sum(probs), 1e-9)
            assignment[idx] = int(self.rng.choice(self.uq_env.n_nodes, p=probs))
        return assignment

    def _measure_greedy(self, pos_vec: np.ndarray) -> np.ndarray:
        return np.clip(np.floor(pos_vec), 0, self.uq_env.n_nodes - 1).astype(int)

    def _stackelberg_pricing(self, prices: np.ndarray, assignment: np.ndarray, n_rounds: int = 2) -> np.ndarray:
        new_prices = prices.copy()
        for _ in range(n_rounds):
            for node_idx, node in enumerate(self.uq_env.nodes):
                demand = float(np.sum(assignment == node_idx)) / max(self.uq_env.n_tasks, 1)
                target_price = node.price_per_mips * (1.0 + 1.5 * demand)
                new_prices[node_idx] = 0.3 * target_price + 0.7 * new_prices[node_idx]
                new_prices[node_idx] = float(
                    np.clip(new_prices[node_idx], node.price_per_mips * 0.5, node.price_per_mips * 2.5)
                )
        return new_prices

    def _adaptive_weights(self, iteration: int) -> Tuple[float, float, float, float, float]:
        progress = iteration / max(self.max_iter, 1)
        w1 = 0.35 - 0.05 * progress
        w2 = 0.20
        w3 = 0.15 + 0.05 * progress
        w4 = 0.10 + 0.10 * progress
        w5 = 0.20 - 0.10 * progress
        total = w1 + w2 + w3 + w4 + w5
        return w1 / total, w2 / total, w3 / total, w4 / total, w5 / total

    def _qpso_update(
        self,
        pos: np.ndarray,
        pbest: np.ndarray,
        gbest: np.ndarray,
        mbest: np.ndarray,
        iteration: int,
    ) -> np.ndarray:
        phi = self.rng.random(len(pos))
        p = phi * pbest + (1.0 - phi) * gbest
        u = self.rng.uniform(1e-10, 1.0, len(pos))
        beta = 0.75 - 0.25 * (iteration / max(self.max_iter, 1))
        delta = beta * np.abs(mbest - pos) * np.log(1.0 / u)
        sign = np.where(self.rng.random(len(pos)) > 0.5, 1.0, -1.0)
        return np.clip(p + sign * delta, 0.0, self.uq_env.n_nodes - 1e-6)

    def _chaotic_perturbation(self, pos: np.ndarray, rate: float = 0.03) -> np.ndarray:
        perturbed = pos.copy()
        mask = self.rng.random(len(pos)) < rate
        if np.any(mask):
            x = np.clip(pos[mask] / max(self.uq_env.n_nodes, 1), 1e-6, 1.0 - 1e-6)
            perturbed[mask] = 4.0 * x * (1.0 - x) * self.uq_env.n_nodes
        return np.clip(perturbed, 0.0, self.uq_env.n_nodes - 1e-6)

    def _update_elite_archive(self, assignment: np.ndarray, prices: np.ndarray, fit: float) -> None:
        self._elite_archive.append((fit, assignment.copy(), prices.copy()))
        self._elite_archive.sort(key=lambda item: item[0])
        self._elite_archive = self._elite_archive[:5]

    def _diversity_reinit(self, positions: np.ndarray, pbest_fit: np.ndarray, stagnation: int) -> None:
        if stagnation < 12 or len(positions) == 0:
            return
        n_reinit = max(1, len(positions) // 3)
        worst_idx = np.argsort(pbest_fit)[-n_reinit:]
        positions[worst_idx] = self.rng.uniform(0.0, self.uq_env.n_nodes, (n_reinit, self.uq_env.n_tasks))
        for k, idx in enumerate(worst_idx[:len(self._elite_archive)]):
            _, elite_assignment, _ = self._elite_archive[k]
            positions[idx] = np.clip(
                elite_assignment.astype(float) + self.rng.normal(0.0, 0.1, self.uq_env.n_tasks),
                0.0,
                self.uq_env.n_nodes - 1e-6,
            )

    def schedule(self, tasks: Optional[List[Task]] = None) -> List[Dict[str, Any]]:
        if tasks is not None:
            self.tasks = tasks
            self.uq_env = _build_uq_environment(self.environment, tasks)
        if not self.tasks:
            self.assignment_log = []
            self.convergence = []
            self.best_prices = None
            self.best_assignment = None
            self.best_fitness = 0.0
            self.last_metrics = {}
            self.last_game_penalty = 0.0
            return []

        positions = self.rng.uniform(0.0, self.uq_env.n_nodes, (self.n_ind, self.uq_env.n_tasks))
        pbest = positions.copy()
        pbest_fit = np.full(self.n_ind, float("inf"))
        gbest = positions[0].copy()
        prices = np.array(
            [
                [node.price_per_mips * self.rng.uniform(0.8, 1.2) for node in self.uq_env.nodes]
                for _ in range(self.n_ind)
            ],
            dtype=float,
        )

        norm_makespan = max(1.0, self.uq_env.n_tasks / max(self.uq_env.n_nodes, 1))
        norm_energy = max(100.0, self.uq_env.n_tasks * 10.0)
        norm_cost = max(10.0, self.uq_env.n_tasks * 0.5)
        norm_penalty = max(1.0, self.uq_env.n_tasks * self.uq_env.n_nodes * 1e4)

        best_fit = float("inf")
        best_assignment = np.zeros(self.uq_env.n_tasks, dtype=int)
        best_prices = prices[0].copy()
        prev_best = float("inf")
        stagnation = 0

        self.convergence = []
        self._elite_archive.clear()

        for iteration in range(self.max_iter):
            weights = self._adaptive_weights(iteration)
            iter_best_fit = float("inf")
            iter_best_pos = positions[0].copy()
            iter_best_assignment = np.zeros(self.uq_env.n_tasks, dtype=int)
            iter_best_prices = prices[0].copy()

            mbest = np.mean(pbest, axis=0)

            for ind in range(self.n_ind):
                positions[ind] = self._qpso_update(positions[ind], pbest[ind], gbest, mbest, iteration)
                positions[ind] = self._chaotic_perturbation(positions[ind], rate=0.03)
                assignment = (
                    self._measure_capacity_weighted(positions[ind])
                    if iteration % 5 == 0
                    else self._measure_greedy(positions[ind])
                )
                prices[ind] = self._stackelberg_pricing(prices[ind], assignment, n_rounds=2)
                fit, _, _ = _fitness_v2(
                    assignment,
                    prices[ind],
                    self.uq_env,
                    weights=weights,
                    norm_makespan=norm_makespan,
                    norm_energy=norm_energy,
                    norm_cost=norm_cost,
                    norm_penalty=norm_penalty,
                )

                if fit < pbest_fit[ind]:
                    pbest_fit[ind] = fit
                    pbest[ind] = positions[ind].copy()
                if fit < iter_best_fit:
                    iter_best_fit = fit
                    iter_best_pos = positions[ind].copy()
                    iter_best_assignment = assignment.copy()
                    iter_best_prices = prices[ind].copy()

            if iter_best_fit < best_fit:
                best_fit = iter_best_fit
                best_assignment = iter_best_assignment.copy()
                best_prices = iter_best_prices.copy()
                gbest = iter_best_pos.copy()
                self._update_elite_archive(best_assignment, best_prices, best_fit)

            stagnation = stagnation + 1 if abs(best_fit - prev_best) < 1e-8 else 0
            prev_best = best_fit
            self._diversity_reinit(positions, pbest_fit, stagnation)
            if stagnation >= 12:
                stagnation = 0
            self.convergence.append(float(best_fit))

        return self._finalize(best_assignment, best_prices, best_fit)

    def assignment_report(self) -> str:
        if not self.assignment_log:
            return "No tasks have been scheduled yet."
        lines = ["=" * 86, "  UQSGS v2 — ASSIGNMENT REPORT", "=" * 86]
        for entry in self.assignment_log:
            lines.append(
                f"  Task {entry['task_id']:>3d}  size={entry['task_size']:>6.1f}  "
                f"-> Node {entry['assigned_node']:>3d}  "
                f"completion={entry['completion_time']:.4f}  deadline={entry['deadline']:.4f}  "
                f"sla={'MISS' if entry['sla_violated'] else 'OK'}"
            )
        lines.append("=" * 86)
        return "\n".join(lines)


def _run_single_algorithm(
    name: str,
    environment: FogEnvironment,
    tasks: List[Task],
    seed: int,
    n_individuals: int,
    max_iter: int,
) -> Dict[str, Any]:
    """Execute one algorithm and normalize its output."""
    local_env = clone_environment(environment)
    local_tasks = clone_tasks(tasks)
    start = time.perf_counter()

    if name == "FCFS":
        scheduler: Any = FCFSScheduler(local_env, local_tasks, seed=seed)
    elif name == "Greedy":
        scheduler = GreedyScheduler(local_env, local_tasks, seed=seed)
    elif name == "PSO":
        scheduler = PSOScheduler(local_env, local_tasks, n_particles=n_individuals, max_iter=max_iter, seed=seed)
    elif name == "QIEA":
        scheduler = QIEAScheduler(local_env, local_tasks, n_individuals=n_individuals, max_iter=max_iter, seed=seed)
    elif name == "Stackelberg":
        scheduler = StackelbergScheduler(local_env, local_tasks, max_iter=max_iter, seed=seed)
    elif name == "UQSGSv2":
        scheduler = QuantumInspiredScheduler(local_env, local_tasks, n_individuals=n_individuals, max_iter=max_iter, seed=seed)
    else:
        raise ValueError(f"Unknown algorithm: {name}")

    scheduler.schedule()
    duration = time.perf_counter() - start
    stats = scheduler.statistics()
    stats["time"] = float(duration)

    return {
        "name": name,
        "scheduler": scheduler,
        "environment": local_env,
        "tasks": local_tasks,
        "assignment_log": scheduler.assignment_log,
        "convergence": list(getattr(scheduler, "convergence", [])),
        "stats": stats,
    }


def run_parallel_algorithms(
    environment: FogEnvironment,
    tasks: List[Task],
    n_individuals: int = 24,
    max_iter: int = 50,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Run all algorithms on the same prepared task set."""
    results: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=len(ALGORITHM_ORDER)) as executor:
        futures = {
            executor.submit(
                _run_single_algorithm,
                name,
                environment,
                tasks,
                seed + idx * 7,
                n_individuals,
                max_iter,
            ): name
            for idx, name in enumerate(ALGORITHM_ORDER)
        }
        for future in as_completed(futures):
            name = futures[future]
            results[name] = future.result()

    return {name: results[name] for name in ALGORITHM_ORDER}


def run_sla_validation_suite(
    environment: FogEnvironment,
    tasks: List[Task],
    n_individuals: int = 24,
    max_iter: int = 50,
    seed: int = 42,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Run tight, mixed, and loose deadline validation cases."""
    suite: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for idx, profile in enumerate(["tight", "mixed", "loose"]):
        env_case = clone_environment(environment)
        task_case = clone_tasks(tasks)
        prepare_tasks_for_environment(task_case, env_case, deadline_profile=profile, seed=seed + idx)
        suite[profile] = run_parallel_algorithms(
            env_case,
            task_case,
            n_individuals=n_individuals,
            max_iter=max_iter,
            seed=seed + idx * 11,
        )
    return suite
