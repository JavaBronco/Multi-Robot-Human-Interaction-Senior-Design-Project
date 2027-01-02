"""A* expert as an ``AgentPolicy`` (cheats: reads the full map from the role's env)."""

import numpy as np

from apps.robot_grid.expert import AStarExpert
from apps.robot_grid.role import RobotRole
from core.embodied.agent_policy import register_policy
from core.embodied.types import Decision, Observation


class AStarPolicy:
    name = "astar"

    def __init__(self, role: RobotRole, energy_weight: float = 1.0, damage_weight: float = 4.0):
        self.expert = AStarExpert(role.env, energy_weight, damage_weight)

    def reset(self) -> None:
        pass

    def act(self, obs: Observation, legal_mask: np.ndarray) -> Decision:
        return Decision(self.expert.next_action())


@register_policy("astar")
def make_astar(role: RobotRole, energy_weight: float = 1.0, damage_weight: float = 4.0, **_):
    return AStarPolicy(role, energy_weight, damage_weight)
