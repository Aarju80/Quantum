"""
tasks.py — Task Model & Generator Module
==========================================

This module defines the Task data class and a TaskGenerator utility
for producing randomised workloads that can be scheduled onto fog
nodes by the Quantum-Inspired Scheduler.

Author : Mini-Project Team
Course : B.Tech (CSE) — Fog Computing & Scheduling
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List


# ---------------------------------------------------------------------------
# Task — a unit of work to be scheduled
# ---------------------------------------------------------------------------

@dataclass
class Task:
    """Represents a single computational task to be assigned to a fog node.

    Attributes
    ----------
    task_id : int
        Unique identifier for the task.
    task_size : float
        Amount of computational workload (arbitrary units).
    assigned_node : int or None
        ID of the fog node this task is assigned to (None if unassigned).
    """

    task_id: int
    task_size: float
    assigned_node: int | None = None
    deadline: float = 0.0
    priority: float = 0.0
    data_size: float = 0.0
    required_memory: float = 0.0
    completion_time: float = 0.0
    sla_violated: bool = False

    def __repr__(self) -> str:
        target = self.assigned_node if self.assigned_node is not None else "—"
        return f"Task(id={self.task_id}, size={self.task_size}, node={target})"


# ---------------------------------------------------------------------------
# TaskGenerator — factory for creating batches of random tasks
# ---------------------------------------------------------------------------

class TaskGenerator:
    """Creates a list of tasks with random workload sizes.

    Parameters
    ----------
    num_tasks : int
        Number of tasks to generate.
    size_range : tuple[float, float]
        (min, max) range for a task's workload size.
    """

    def __init__(
        self,
        num_tasks: int = 10,
        size_range: tuple[float, float] = (5.0, 30.0),
    ) -> None:
        self.num_tasks = num_tasks
        self.size_range = size_range

    def generate(self) -> List[Task]:
        """Generate and return a list of Task objects.

        Sizes are drawn uniformly from *self.size_range* and rounded to one
        decimal place.

        Returns
        -------
        list[Task]
            A list of newly created Task instances.
        """
        low, high = self.size_range
        return [
            Task(
                task_id=i + 1,
                task_size=round(random.uniform(low, high), 1),
            )
            for i in range(self.num_tasks)
        ]

    @staticmethod
    def summary(tasks: List[Task]) -> str:
        """Return a human-readable summary of a task list.

        Parameters
        ----------
        tasks : list[Task]
            The tasks to summarise.

        Returns
        -------
        str
            Multi-line summary string.
        """
        if not tasks:
            return "No tasks generated."

        total = sum(t.task_size for t in tasks)
        avg = total / len(tasks)
        lines = [
            "=" * 50,
            "  GENERATED TASKS",
            "=" * 50,
        ]
        for t in tasks:
            lines.append(f"  Task {t.task_id:>3d}  |  Size: {t.task_size:>6.1f}")
        lines.append("-" * 50)
        lines.append(
            f"  Total Tasks : {len(tasks)}   |   "
            f"Total Size : {total:.1f}   |   Avg Size : {avg:.1f}"
        )
        lines.append("=" * 50)
        return "\n".join(lines)
