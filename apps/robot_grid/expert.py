"""A* expert with full map knowledge: the demonstrator for VLA fine-tuning."""

import heapq

import numpy as np

from apps.robot_grid.env import RobotGridEnv
from apps.robot_grid.rules import N_ACTIONS, WAIT


def plan(env: RobotGridEnv, energy_weight: float = 1.0, damage_weight: float = 4.0) -> list[int]:
    """Cheapest action sequence from ``env.pos`` to ``env.goal`` (empty if unreachable).

    Edge cost = energy_weight * energy + damage_weight * damage + 1 (time). The heuristic is the
    Manhattan distance / 2 (a jump covers 2 cells for >= 1 cost), so it stays admissible.
    """
    start, goal = env.pos, env.goal
    if start == goal:
        return []

    def h(p: tuple[int, int]) -> float:
        return (abs(p[0] - goal[0]) + abs(p[1] - goal[1])) / 2

    frontier: list[tuple[float, float, tuple[int, int]]] = [(h(start), 0.0, start)]
    best = {start: 0.0}
    parent: dict[tuple[int, int], tuple[tuple[int, int], int]] = {}
    while frontier:
        _, g, pos = heapq.heappop(frontier)
        if pos == goal:
            break
        if g > best[pos]:
            continue
        for a in range(N_ACTIONS):
            if a == WAIT:
                continue
            out = env.rules.outcome(env.grid, pos, a)
            if out is None:
                continue
            ng = g + energy_weight * out.energy + damage_weight * out.damage + 1.0
            if ng < best.get(out.pos, np.inf):
                best[out.pos] = ng
                parent[out.pos] = (pos, a)
                heapq.heappush(frontier, (ng + h(out.pos), ng, out.pos))
    if goal not in parent:
        return []
    actions, node = [], goal
    while node != start:
        node, a = parent[node]
        actions.append(a)
    return actions[::-1]


class AStarExpert:
    """Replans every step, so it follows mid-episode goal changes too."""

    def __init__(self, env: RobotGridEnv, energy_weight: float = 1.0, damage_weight: float = 4.0):
        self.env, self.energy_weight, self.damage_weight = env, energy_weight, damage_weight

    def next_action(self) -> int:
        path = plan(self.env, self.energy_weight, self.damage_weight)
        return path[0] if path else WAIT
