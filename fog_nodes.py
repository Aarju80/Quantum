"""
fog_nodes.py — Fog Node Simulator Module
==========================================

This module defines the FogNode and FogEnvironment classes that model
fog computing infrastructure.  Each fog node has a finite processing
capacity and tracks its current workload.  The FogEnvironment manages
a collection of fog nodes and provides utilities for bulk operations
such as resetting all nodes or generating summary statistics.

Author : Mini-Project Team
Course : B.Tech (CSE) — Fog Computing & Scheduling
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List


# ---------------------------------------------------------------------------
# FogNode — represents a single edge/fog computing node
# ---------------------------------------------------------------------------

@dataclass
class FogNode:
    """A single fog-computing node with fixed capacity and mutable load.

    Attributes
    ----------
    node_id : int
        Unique identifier for the node.
    total_capacity : float
        Maximum workload the node can handle (arbitrary units).
    current_load : float
        Workload currently assigned to this node.
    assigned_tasks : list[int]
        IDs of tasks that have been scheduled on this node.
    """

    node_id: int
    total_capacity: float
    current_load: float = 0.0
    assigned_tasks: List[int] = field(default_factory=list)

    # -- Derived properties -------------------------------------------------

    @property
    def available_capacity(self) -> float:
        """Return remaining capacity on this node.

        This is a key value used by the Quantum-Inspired scheduler to
        compute selection probabilities.
        """
        return max(self.total_capacity - self.current_load, 0.0)

    @property
    def load_percentage(self) -> float:
        """Return current load as a percentage of total capacity."""
        if self.total_capacity == 0:
            return 0.0
        return (self.current_load / self.total_capacity) * 100.0

    # -- Mutating helpers ---------------------------------------------------

    def assign_task(self, task_id: int, task_size: float) -> None:
        """Assign a task to this node and update its load.

        Parameters
        ----------
        task_id : int
            Identifier of the task being assigned.
        task_size : float
            Workload units the task requires.
        """
        self.current_load += task_size
        self.assigned_tasks.append(task_id)

    def reset(self) -> None:
        """Clear all assigned tasks and reset load to zero."""
        self.current_load = 0.0
        self.assigned_tasks.clear()

    # -- Display ------------------------------------------------------------

    def status_report(self) -> str:
        """Return a human-readable single-line status summary."""
        return (
            f"Node {self.node_id:>3d}  |  "
            f"Capacity: {self.total_capacity:7.1f}  |  "
            f"Load: {self.current_load:7.1f}  |  "
            f"Usage: {self.load_percentage:5.1f}%  |  "
            f"Tasks: {len(self.assigned_tasks)}"
        )

    def __repr__(self) -> str:
        return (
            f"FogNode(id={self.node_id}, capacity={self.total_capacity}, "
            f"load={self.current_load})"
        )


# ---------------------------------------------------------------------------
# FogEnvironment — manages a collection of FogNodes
# ---------------------------------------------------------------------------

class FogEnvironment:
    """A fog computing environment consisting of multiple FogNodes.

    Parameters
    ----------
    num_nodes : int
        Number of fog nodes to create.
    capacity_range : tuple[float, float]
        (min, max) range for randomly assigning total capacity to nodes.
    """

    def __init__(
        self,
        num_nodes: int = 5,
        capacity_range: tuple[float, float] = (50.0, 150.0),
    ) -> None:
        self.nodes: List[FogNode] = []
        self._create_nodes(num_nodes, capacity_range)

    # -- Node creation ------------------------------------------------------

    def _create_nodes(
        self, num_nodes: int, capacity_range: tuple[float, float]
    ) -> None:
        """Instantiate *num_nodes* FogNode objects with random capacities.

        Capacities are drawn uniformly from *capacity_range* and rounded
        to one decimal place.
        """
        low, high = capacity_range
        self.nodes = [
            FogNode(
                node_id=i + 1,
                total_capacity=round(random.uniform(low, high), 1),
            )
            for i in range(num_nodes)
        ]

    # -- Bulk operations ----------------------------------------------------

    def reset_all(self) -> None:
        """Reset every node in the environment."""
        for node in self.nodes:
            node.reset()

    # -- Statistics ---------------------------------------------------------

    def total_capacity(self) -> float:
        """Return the sum of all node capacities."""
        return sum(n.total_capacity for n in self.nodes)

    def total_load(self) -> float:
        """Return the sum of all current loads."""
        return sum(n.current_load for n in self.nodes)

    def average_load_percentage(self) -> float:
        """Return the mean load percentage across all nodes."""
        if not self.nodes:
            return 0.0
        return sum(n.load_percentage for n in self.nodes) / len(self.nodes)

    def summary(self) -> str:
        """Return a multi-line summary of the entire environment."""
        lines = [
            "=" * 70,
            "  FOG ENVIRONMENT — NODE STATUS REPORT",
            "=" * 70,
        ]
        for node in self.nodes:
            lines.append(node.status_report())
        lines.append("-" * 70)
        lines.append(
            f"  Total Capacity : {self.total_capacity():>8.1f}   |   "
            f"Total Load : {self.total_load():>8.1f}   |   "
            f"Avg Usage : {self.average_load_percentage():>5.1f}%"
        )
        lines.append("=" * 70)
        return "\n".join(lines)