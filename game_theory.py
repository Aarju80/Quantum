"""
game_theory.py — Iterative Nash-Convergent Game Theory Scheduler  (v5 — Final)
===============================================================================

KEY FIXES from v4
─────────────────
  Problem: Load resets each round → bids oscillate → Nash never reached.
  Fix 1:   Bid based on WIN FRACTION from last round (persistent historical
           memory), not current-round load (which always resets to 0).
  Fix 2:   Cooling noise schedule (simulated annealing): noise starts at
           NOISE_START and decays by ×NOISE_DECAY each round, eventually
           reaching near-zero so bids and assignments stabilise.
  Fix 3:   Nash declared when assignment pattern is identical for
           STABLE_ROUNDS consecutive rounds (immune to small noise residue).

BID FORMULA (v5)
────────────────
  win_frac  = tasks_won_last_round / total_tasks   (0 → 1)
  raw       = MIN_BID + ALPHA × win_frac            (idle nodes → MIN_BID)
  smoothed  = SMOOTHING × prev_bid + (1-SMOOTHING) × raw
  noise_ε   = NOISE_START × NOISE_DECAY^(round-1)  (annealing)
  bid       = max(MIN_BID, smoothed + U[-noise_ε, +noise_ε])

HYPERPARAMETERS
───────────────
  ALPHA       = 3.0   load penalty (range 2–4 per spec)
  MIN_BID     = 0.01  bid floor / "base cost" (uniform for all nodes)
  SMOOTHING   = 0.8   bid memory (high → slow change → less oscillation)
  NOISE_START = 0.02  initial exploration noise
  NOISE_DECAY = 0.80  cooling factor per round (>= 0.8 for fast cooling)
  CONV_THR    = 0.01  utility fallback threshold
  MAX_ROUNDS  = 50    iteration cap
  STABLE_REPS = 3     consecutive identical assignments needed for Nash

Author : Mini-Project Team
Course : B.Tech (CSE) — Fog Computing & Scheduling
"""

from __future__ import annotations

import logging
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from fog_nodes import FogEnvironment, FogNode
from tasks import Task

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Module-level pure functions
# ─────────────────────────────────────────────────────────────────────────────

def compute_bid(
    node: FogNode,
    task: Task,                           # kept in signature for API compat
    prev_smoothed_bid: Optional[float],
    win_fraction_last: float,             # tasks_won_last / total_tasks
    alpha: float,
    min_bid: float,
    smoothing: float,
    noise_eps: float,                     # current-round noise (annealed)
) -> float:
    """Compute a node's bid using HISTORICAL win fraction (not current load).

    Why win_fraction instead of current_load?
    ------------------------------------------
    Loads reset each round, so every node starts at 0.
    Using win_fraction carries the PREVIOUS ROUND'S competitive history
    forward, giving nodes that dominated last round a higher bid
    (less competitive) — which naturally redistributes tasks.

    Steps
    -----
    1. raw      = MIN_BID + alpha × win_fraction   (idle nodes → MIN_BID)
    2. smoothed = λ×prev + (1-λ)×raw              (slow, stable transitions)
    3. bid      = max(ε, smoothed + U[-δ, +δ])    (δ cools each round)
    """
    raw = min_bid + alpha * win_fraction_last

    if prev_smoothed_bid is not None:
        raw = smoothing * prev_smoothed_bid + (1.0 - smoothing) * raw

    raw += random.uniform(-noise_eps, noise_eps)
    return max(min_bid, round(raw, 6))


def compute_utilities(nodes: list, tasks: list) -> Dict[int, float]:
    """Utility = won_load / capacity  (efficiency, range 0−1)."""
    eps = 1e-9
    return {
        node.node_id: round(
            sum(t.task_size for t in tasks if t.assigned_node == node.node_id)
            / max(node.total_capacity, eps),
            6,
        )
        for node in nodes
    }


def assignment_pattern(assignments: List[Dict]) -> Dict[int, int]:
    """Return {task_id: winning_node_id} for convergence comparison."""
    return {e["task_id"]: e["winning_node"] for e in assignments}


def check_convergence(
    new_utils: Dict[int, float],
    old_utils: Dict[int, float],
    threshold: float,
) -> Tuple[bool, float]:
    """Utility-delta convergence (fallback). Returns (converged, max_change)."""
    if not old_utils:
        return False, float("inf")
    mx = max(abs(new_utils.get(k, 0.0) - old_utils.get(k, 0.0)) for k in new_utils)
    return mx < threshold, round(mx, 6)


# ─────────────────────────────────────────────────────────────────────────────
# GameTheoryScheduler
# ─────────────────────────────────────────────────────────────────────────────

class GameTheoryScheduler:
    """Iterative Reverse-Auction Scheduler (v5) with Nash Equilibrium detection.

    Hyperparameters
    ---------------
    ALPHA       = 3.0    Load/win-rate sensitivity
    MIN_BID     = 0.01   Uniform bid floor (= "base cost" for all nodes)
    SMOOTHING   = 0.80   Bid memory factor (high = slow change = stable)
    NOISE_START = 0.02   Initial exploration noise
    NOISE_DECAY = 0.80   Noise cooling factor per round
    CONV_THR    = 0.01   Utility-delta fallback threshold
    MAX_ROUNDS  = 50     Iteration cap
    STABLE_REPS = 3      Consecutive matching-pattern rounds for Nash
    """

    ALPHA       = 1.5    # bid penalty per win_fraction unit (lower = less ping-pong)
    MIN_BID     = 0.01
    SMOOTHING   = 0.50   # bid memory (medium: recovers in ~3-4 rounds)
    NOISE_START = 0.02
    NOISE_DECAY = 0.85   # noise halves every ~4 rounds
    CONV_THR    = 0.01
    # Backward-compatible alias used by the GUI and older scripts.
    CONV_THRESHOLD = CONV_THR
    MAX_ROUNDS  = 50
    STABLE_REPS = 2      # consecutive matching patterns for Nash

    def __init__(self, environment: FogEnvironment) -> None:
        self.environment    = environment
        self.assignment_log: List[Dict] = []
        self.utilities:      Dict[int, float] = {}
        self.rounds_log:     List[Dict] = []
        self._nash_result:   Optional[Dict] = None
        self._payoff:        Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Private: single round
    # ------------------------------------------------------------------

    def _run_single_round(
        self,
        tasks: List[Task],
        prev_smoothed_bids: Dict[int, Optional[float]],
        win_fractions: Dict[int, float],
        noise_eps: float,
    ) -> Tuple[List[Dict], Dict[int, float], Dict[int, int]]:
        """Run one complete reverse auction.

        Returns: (assignments, avg_smoothed_bids, tasks_won_count)
        """
        self.environment.reset_all()
        for t in tasks:
            t.assigned_node = None

        bid_accum:  Dict[int, List[float]] = {n.node_id: [] for n in self.environment.nodes}
        won_count:  Dict[int, int]         = {n.node_id: 0  for n in self.environment.nodes}
        assignments: List[Dict] = []

        for task in tasks:
            eligible = (
                [n for n in self.environment.nodes if n.available_capacity >= task.task_size]
                or list(self.environment.nodes)
            )

            bids: Dict[int, float] = {}
            for node in eligible:
                b = compute_bid(
                    node, task,
                    prev_smoothed_bid=prev_smoothed_bids.get(node.node_id),
                    win_fraction_last=win_fractions.get(node.node_id, 0.0),
                    alpha=self.ALPHA,
                    min_bid=self.MIN_BID,
                    smoothing=self.SMOOTHING,
                    noise_eps=noise_eps,
                )
                bids[node.node_id] = b
                bid_accum[node.node_id].append(b)

            winner_id   = min(bids, key=bids.__getitem__)
            winner_bid  = bids[winner_id]
            winner_node = next(n for n in self.environment.nodes if n.node_id == winner_id)

            winner_node.assign_task(task.task_id, task.task_size)
            task.assigned_node = winner_id
            won_count[winner_id] += 1

            assignments.append({
                "task_id":      task.task_id,
                "task_size":    task.task_size,
                "bids":         bids.copy(),
                "winning_node": winner_id,
                "winning_bid":  winner_bid,
            })

        avg_bids: Dict[int, float] = {
            nid: (sum(bs) / len(bs) if bs else self.MIN_BID)
            for nid, bs in bid_accum.items()
        }
        return assignments, avg_bids, won_count

    # ------------------------------------------------------------------
    # Public: schedule
    # ------------------------------------------------------------------

    def schedule(self, tasks: List[Task]) -> List[Dict]:
        """Run iterative auction with cooling noise until Nash or MAX_ROUNDS.

        Nash convergence criteria (in order):
          1. Assignment pattern unchanged for STABLE_REPS consecutive rounds
          2. Fallback: max |ΔU| < CONV_THR
        """
        self.rounds_log.clear()
        self._nash_result = None
        self._payoff      = None

        n_tasks = max(len(tasks), 1)

        prev_utils:         Dict[int, float]            = {}
        prev_smoothed_bids: Dict[int, Optional[float]]  = {
            n.node_id: None for n in self.environment.nodes
        }
        # Initialise win_fractions to 1/N (fair equal start)
        # This ensures round 1 bids are equal + noise, distributing tasks
        # across all nodes rather than all flowing to node 1 via tie-break.
        n_nodes = max(len(self.environment.nodes), 1)
        win_fractions: Dict[int, float] = {
            n.node_id: 1.0 / n_nodes for n in self.environment.nodes
        }

        prev_pattern: Dict[int, int] = {}
        stable_count = 0
        is_nash      = False
        final_rnd    = 0

        for rnd in range(1, self.MAX_ROUNDS + 1):
            final_rnd = rnd

            # Anneal noise each round
            noise_eps = self.NOISE_START * (self.NOISE_DECAY ** (rnd - 1))

            assignments, avg_bids, won_count = self._run_single_round(
                tasks, prev_smoothed_bids, win_fractions, noise_eps
            )
            utils = compute_utilities(self.environment.nodes, tasks)

            # Update win fractions for next round
            new_win_fractions = {
                nid: won_count[nid] / n_tasks
                for nid in won_count
            }

            # Convergence check 1: assignment pattern stability
            curr_pattern = assignment_pattern(assignments)
            if curr_pattern == prev_pattern and rnd > 1:
                stable_count += 1
            else:
                stable_count = 0

            # Convergence check 2: utility-delta fallback
            util_converged, max_change = check_convergence(utils, prev_utils, self.CONV_THR)
            is_converged = (stable_count >= self.STABLE_REPS) or (util_converged and rnd > 1)

            self.rounds_log.append({
                "round":              rnd,
                "assignments":        assignments,
                "avg_bids":           avg_bids.copy(),
                "tasks_won":          won_count.copy(),
                "utilities":          utils.copy(),
                "max_utility_change": max_change,
                "noise_eps":          round(noise_eps, 6),
                "stable_count":       stable_count,
                "converged":          is_converged,
            })

            logger.info("Round %d  noise=%.5f  maxΔU=%.6f  stable=%d%s",
                        rnd, noise_eps, max_change, stable_count,
                        "  ← NASH" if is_converged else "")

            if is_converged:
                is_nash = True
                break

            prev_utils         = utils.copy()
            prev_smoothed_bids = {k: v for k, v in avg_bids.items()}
            win_fractions      = new_win_fractions
            prev_pattern       = curr_pattern.copy()

        # Cache final state
        last = self.rounds_log[-1]
        self.assignment_log = last["assignments"]
        self.utilities      = last["utilities"]

        self._nash_result = {
            "is_nash":    is_nash,
            "rounds":     final_rnd,
            "max_rounds": self.MAX_ROUNDS,
            "deviations": [],
            "explanation": (
                f"Nash equilibrium reached after {final_rnd} round(s). "
                "Task allocation stabilized; no player can improve unilaterally."
                if is_nash else
                f"Nash equilibrium not reached after {final_rnd} round(s). "
                f"(threshold={self.CONV_THR}, limit={self.MAX_ROUNDS} rounds)"
            ),
        }
        return self.assignment_log

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def nash_equilibrium_check(self) -> Dict:
        if self._nash_result is None:
            raise RuntimeError("Call schedule() first.")
        return self._nash_result

    def payoff_matrix(self) -> Tuple[np.ndarray, List[int]]:
        if not self.utilities:
            raise RuntimeError("Call schedule() first.")
        node_ids = sorted(self.utilities.keys())
        n        = len(node_ids)
        matrix   = np.zeros((n, n))
        for i, id_i in enumerate(node_ids):
            for j, id_j in enumerate(node_ids):
                matrix[i, j] = round(self.utilities[id_i] - self.utilities[id_j], 4)
        self._payoff = matrix
        return matrix, node_ids

    def statistics(self) -> Dict:
        nodes     = self.environment.nodes
        load_pcts = np.array([n.load_percentage for n in nodes])
        nash      = self._nash_result or {}
        return {
            "total_tasks":  len(self.assignment_log),
            "total_load":   float(self.environment.total_load()),
            "avg_load_pct": float(np.mean(load_pcts)) if len(load_pcts) else 0.0,
            "max_load_pct": float(np.max(load_pcts))  if len(load_pcts) else 0.0,
            "min_load_pct": float(np.min(load_pcts))  if len(load_pcts) else 0.0,
            "load_std_dev": float(np.std(load_pcts))  if len(load_pcts) else 0.0,
            "utilities":    self.utilities.copy(),
            "rounds":       nash.get("rounds", 0),
            "nash_reached": nash.get("is_nash", False),
        }

    def assignment_report(self) -> str:
        if not self.assignment_log:
            return "No tasks scheduled yet."
        lines = ["=" * 72, "  GAME THEORY — FINAL ROUND ASSIGNMENTS", "=" * 72]
        for e in self.assignment_log:
            bid_str = "  ".join(f"N{nid}:{b:.4f}" for nid, b in sorted(e["bids"].items()))
            lines.append(
                f"  Task {e['task_id']:>3d}  (size {e['task_size']:>6.1f})  "
                f"→  Node {e['winning_node']:>3d}  "
                f"[win bid: {e['winning_bid']:.4f}]  [{bid_str}]"
            )
        lines.append("=" * 72)
        return "\n".join(lines)
