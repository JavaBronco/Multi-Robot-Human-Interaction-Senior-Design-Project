"""Phase 2 movement rules: same 17 actions as the grid, but legality and cost depend on height.

The action set (walk/climb/jump/crawl x N/E/S/W + wait) is unchanged from Phase 1, so every
policy, the token mapper, the action log and the HCI layer carry over. What changes is *why* a
move is legal:

* walk: no boulder on the target and |dh| <= step_max. Energy walk + uphill * max(dh, 0);
  sand costs more and does damage.
* crawl: no boulder and |dh| <= crawl_max. Energy crawl + uphill * max(dh, 0).
* climb: the target's top (boulder or ground) is step_max < dh <= climb_max.
  Energy climb + 2 * uphill * dh.
* jump: lands 2 cells away on ground with -drop_max <= dh <= step_max, and the cell in between
  is at most jump_clear above us. Damage on bedrock or a big drop.
* wait: always legal, no cost.

(dh = target height - current height, in metres.)

Cells in ``terrain.blocked`` (other robots) can't be entered by any move; a jump may pass over
one. Moves never leave the map.
"""

from dataclasses import dataclass

import numpy as np

from apps.robot_grid.rules import (
    BEDROCK,
    BIG_ROCK,
    CLIMB,
    CRAWL,
    JUMP,
    N_ACTIONS,
    SAND,
    WAIT,
    WALK,
    decode_action,
)
from apps.robot_sim3d.terrain import Terrain3D
from core.interfaces.rule_filter import RuleFilter


@dataclass
class Sim3DCosts:
    step_max: float = 0.25  # highest step walk can take, up or down (m)
    crawl_max: float = 0.15
    climb_max: float = 0.9
    drop_max: float = 0.6  # biggest drop a jump may land
    jump_clear: float = 0.6  # tallest obstacle a jump can clear
    walk_energy: float = 1.0
    walk_sand_energy: float = 2.0
    walk_sand_damage: float = 1.0
    crawl_energy: float = 2.0
    climb_energy: float = 3.0
    jump_energy: float = 3.0
    jump_bedrock_damage: float = 1.0
    hard_landing_drop: float = 0.4  # a jump dropping more than this also does damage
    uphill_energy: float = 4.0  # extra energy per metre climbed
    wait_energy: float = 0.0


@dataclass
class Outcome3D:
    pos: tuple[int, int]
    energy: float
    damage: float
    dh: float  # height change (m)


class Sim3DRuleFilter(RuleFilter):
    def __init__(self, costs: Sim3DCosts) -> None:
        super().__init__(N_ACTIONS)
        self.costs = costs

    def outcome(self, terrain: Terrain3D, pos: tuple[int, int], action: int) -> Outcome3D | None:
        k = self.costs
        if action == WAIT:
            return Outcome3D(pos, k.wait_energy, 0.0, 0.0)
        kind, (dr, dc) = decode_action(action)
        dist = 2 if kind == JUMP else 1
        target = (pos[0] + dr * dist, pos[1] + dc * dist)
        if not terrain.in_bounds(target) or target in terrain.blocked:
            return None
        here = terrain.top(pos)
        ttype = terrain.types[target]
        boulder = ttype == BIG_ROCK
        dh = terrain.top(target) - here
        up = max(dh, 0.0)

        if kind == CLIMB:
            if k.step_max < dh <= k.climb_max:
                return Outcome3D(target, k.climb_energy + 2 * k.uphill_energy * up, 0.0, dh)
            return None
        if boulder:
            return None
        if kind == WALK:
            if abs(dh) > k.step_max:
                return None
            if ttype == SAND:
                e = k.walk_sand_energy + k.uphill_energy * up
                return Outcome3D(target, e, k.walk_sand_damage, dh)
            return Outcome3D(target, k.walk_energy + k.uphill_energy * up, 0.0, dh)
        if kind == CRAWL:
            if abs(dh) > k.crawl_max:
                return None
            return Outcome3D(target, k.crawl_energy + k.uphill_energy * up, 0.0, dh)
        # jump
        mid = (pos[0] + dr, pos[1] + dc)
        if terrain.top(mid) - here > k.jump_clear:
            return None
        if not (-k.drop_max <= dh <= k.step_max):
            return None
        damage = k.jump_bedrock_damage if ttype == BEDROCK else 0.0
        if -dh > k.hard_landing_drop:
            damage += 1.0
        return Outcome3D(target, k.jump_energy + k.uphill_energy * up, damage, dh)

    def mask(self, state: tuple[Terrain3D, tuple[int, int]]) -> np.ndarray:
        terrain, pos = state
        return np.array(
            [self.outcome(terrain, pos, a) is not None for a in range(N_ACTIONS)], dtype=np.int8
        )
