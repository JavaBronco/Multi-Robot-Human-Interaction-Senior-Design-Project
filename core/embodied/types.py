"""Embodiment-agnostic data types shared by the robot and NPC/Pokémon agents.

Nothing here imports an app. A robot fills ``Observation.image`` from a rendered grid (Phase 1)
or a simulated camera (Phase 2); a Pokémon/NPC adapter would fill it with a game-screen frame
and put the battle or dialogue text into ``instruction``.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Observation:
    """What a VLA-style policy sees at one step.

    Attributes:
        image: RGB uint8 array of shape (H, W, 3), or None for text-only (action-log) agents.
        instruction: Natural-language task, e.g. "Move toward the goal to the north-east."
        status: Scalar state the agent knows about itself (energy, health, goal direction...).
        embodiment: Which action mapping applies, e.g. "robot_grid" or "pokemon_npc".
        raw: The env's native observation dict, for non-VLA backends such as masked PPO.
        actions: Legal actions with rule-filter effects (``core.embodied.action_log``).
        action_log: The rendered action-log text the policy reads (empty if not built).
        history: Short descriptions of the last few steps, oldest first.
    """

    image: np.ndarray | None
    instruction: str
    status: Mapping[str, Any]
    embodiment: str
    raw: Mapping[str, np.ndarray] | None = None
    actions: tuple[Any, ...] = ()
    action_log: str = ""
    history: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        img = self.image
        if img is None:
            return
        if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"image must be uint8 (H, W, 3), got {img.dtype} {img.shape}")


@dataclass(frozen=True)
class Decision:
    """A policy's chosen action plus what evaluation needs to know about how it was chosen.

    Attributes:
        action: Index into the embodiment's discrete action space. Always legal.
        illegal_attempt: The model's unconstrained choice was illegal (before masking/clamping).
        clamped: The output had to be projected onto a different, legal action.
        info: Backend-specific extras (raw model output, scores, latency...).
    """

    action: int
    illegal_attempt: bool = False
    clamped: bool = False
    info: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------- HCI events (human -> agent)


@dataclass(frozen=True)
class Instruction:
    """Replace the agent's current language task mid-episode."""

    text: str


@dataclass(frozen=True)
class Question:
    """A question the agent must answer about what it sees or is doing."""

    text: str


class InterventionKind(Enum):
    PAUSE = "pause"
    RESUME = "resume"
    STEP = "step"  # run exactly one step while paused
    OVERRIDE = "override"  # force the next action (still checked by the rule filter)
    SET_GOAL = "set_goal"


@dataclass(frozen=True)
class Intervention:
    """Direct human control.

    ``action`` is required for OVERRIDE (an action index or name); ``goal`` for SET_GOAL
    (embodiment-specific, e.g. a (row, col) cell for the robot or a map location for an NPC).
    """

    kind: InterventionKind
    action: int | str | None = None
    goal: Any = None


HCIEvent = Instruction | Question | Intervention
