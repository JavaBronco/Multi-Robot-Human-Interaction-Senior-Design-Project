"""Robot env state -> embodiment-agnostic ``Observation`` (image + language + status)."""

import numpy as np

from apps.robot_grid.env import RobotGridEnv
from apps.robot_grid.instructions import InstructionBuilder, compass_direction
from apps.robot_grid.render import GridRenderer, Renderer
from core.embodied.types import Observation

EMBODIMENT = "robot_grid"


class RobotObsAdapter:
    """Combines a renderer and an instruction builder.

    Phase 2 passes a simulated-camera renderer here; nothing downstream changes.
    """

    def __init__(
        self, renderer: Renderer | None = None, instructions: InstructionBuilder | None = None
    ) -> None:
        self.renderer = renderer or GridRenderer()
        self.instructions = instructions or InstructionBuilder()

    def __call__(
        self,
        env: RobotGridEnv,
        raw_obs: dict[str, np.ndarray] | None = None,
        human_task: str | None = None,
    ) -> Observation:
        drow, dcol = env.goal[0] - env.pos[0], env.goal[1] - env.pos[1]
        status = {
            "energy": max(env.energy, 0.0) / env.max_energy,
            "health": max(env.health, 0.0) / env.max_health,
            "energy_abs": float(env.energy),
            "health_abs": float(env.health),
            "goal_drow": int(drow),
            "goal_dcol": int(dcol),
            "goal_direction": compass_direction(drow, dcol),
            "goal_distance": abs(drow) + abs(dcol),
            "steps": int(env.steps),
        }
        return Observation(
            image=self.renderer(env),
            instruction=self.instructions.build(env, human_task),
            status=status,
            embodiment=EMBODIMENT,
            raw=raw_obs,
        )
