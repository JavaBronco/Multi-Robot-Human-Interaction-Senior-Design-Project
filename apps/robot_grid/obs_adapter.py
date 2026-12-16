"""Robot env state -> embodiment-agnostic ``Observation`` (image + language + status)."""

from collections.abc import Sequence

import numpy as np

from apps.robot_grid.action_log import robot_action_log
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
        self.embodiment = EMBODIMENT

    def __call__(
        self,
        env: RobotGridEnv,
        raw_obs: dict[str, np.ndarray] | None = None,
        human_task: str | None = None,
        history: Sequence[str] = (),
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
        instruction = self.instructions.build(env, human_task)
        mask = env.rules.mask((env.grid, env.pos))
        task = human_task.strip() if human_task else self.instructions.task(env)
        cands, log = robot_action_log(env, mask, task, self.embodiment, history)
        return Observation(
            image=self.renderer(env) if self.renderer is not None else None,
            instruction=instruction,
            status=status,
            embodiment=self.embodiment,
            raw=raw_obs,
            actions=cands,
            action_log=log,
            history=tuple(history),
        )
