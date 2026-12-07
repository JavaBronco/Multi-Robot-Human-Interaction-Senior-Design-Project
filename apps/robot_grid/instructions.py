"""Language instructions built from env state, with template variety for training."""

import math

import numpy as np

from apps.robot_grid.env import RobotGridEnv
from apps.robot_grid.rules import SAND, TERRAINS

COMPASS = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")

TASK_TEMPLATES = (
    "Move toward the goal to the {direction}.",
    "Head {direction} to reach the goal.",
    "Navigate to the goal, which is {direction} of you.",
    "Drive {direction} toward the target.",
    "Reach the goal {distance} cells away to the {direction}.",
)
STATUS_TEMPLATES = (
    "Energy {energy}%, health {health}%.",
    "You have {energy}% energy and {health}% health left.",
)
HINTS = ("Avoid sand.", "Sand nearby: it costs extra energy and damage.", "Watch out for sand.")


def terrain_types(env) -> np.ndarray:
    """Per-cell terrain indices: the grid itself (Phase 1) or ``Terrain3D.types`` (Phase 2)."""
    return getattr(env.grid, "types", env.grid)


def compass_direction(drow: float, dcol: float) -> str:
    """8-way compass name of the offset (drow, dcol). North is row - 1; "here" if zero."""
    if drow == 0 and dcol == 0:
        return "here"
    angle = math.degrees(math.atan2(dcol, -drow)) % 360  # 0 = north, clockwise
    return COMPASS[int((angle + 22.5) // 45) % 8]


class InstructionBuilder:
    """Builds "<task> <status> [hint]" strings.

    With ``randomize=True`` templates are sampled (training data variety); otherwise the first
    template is always used so evaluation is deterministic. A human instruction replaces the
    task sentence; status and hints are still appended when ``append_status`` is set.
    """

    def __init__(self, randomize: bool = False, seed: int = 0, append_status: bool = True):
        self.randomize = randomize
        self.append_status = append_status
        self.rng = np.random.default_rng(seed)

    def _pick(self, options: tuple[str, ...]) -> str:
        return options[int(self.rng.integers(len(options)))] if self.randomize else options[0]

    def task(self, env: RobotGridEnv) -> str:
        drow, dcol = env.goal[0] - env.pos[0], env.goal[1] - env.pos[1]
        if drow == 0 and dcol == 0:
            return "You are at the goal."
        return self._pick(TASK_TEMPLATES).format(
            direction=compass_direction(drow, dcol), distance=abs(drow) + abs(dcol)
        )

    def status(self, env: RobotGridEnv) -> str:
        return self._pick(STATUS_TEMPLATES).format(
            energy=round(100 * max(env.energy, 0) / env.max_energy),
            health=round(100 * max(env.health, 0) / env.max_health),
        )

    def hint(self, env: RobotGridEnv) -> str | None:
        r = env.view_radius
        r0, c0 = max(env.pos[0] - r, 0), max(env.pos[1] - r, 0)
        window = terrain_types(env)[r0 : env.pos[0] + r + 1, c0 : env.pos[1] + r + 1]
        return self._pick(HINTS) if (window == SAND).any() else None

    def build(self, env: RobotGridEnv, human_task: str | None = None) -> str:
        parts = [human_task.strip() if human_task else self.task(env)]
        if self.append_status:
            parts.append(self.status(env))
            hint = self.hint(env)
            if hint:
                parts.append(hint)
        return " ".join(parts)


def visible_terrain(env: RobotGridEnv) -> dict[str, int]:
    """Count of each terrain class in the robot's view window (used by Q&A)."""
    r = env.view_radius
    r0, c0 = max(env.pos[0] - r, 0), max(env.pos[1] - r, 0)
    window = terrain_types(env)[r0 : env.pos[0] + r + 1, c0 : env.pos[1] + r + 1]
    return {t: int((window == i).sum()) for i, t in enumerate(TERRAINS)}
