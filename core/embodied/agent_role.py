"""``AgentRole``: the agent-side API the HCI layer drives (robot now, NPC later)."""

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from core.embodied.types import Observation


@dataclass
class StepResult:
    """What happened after one action."""

    obs: Observation
    reward: float
    done: bool
    success: bool
    info: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class AgentRole(Protocol):
    """Wraps one embodiment's env so the same HCI controller can drive any agent.

    The robot implementation is ``apps.robot_grid.role.RobotRole``. A Pokémon/NPC role would
    wrap its battle or overworld env: ``observe`` returns the game screen plus battle text,
    ``set_goal`` sets a destination or battle objective, and ``action_names`` lists game controls.
    """

    embodiment: str
    action_names: tuple[str, ...]

    def reset(self, scenario_seed: int | None = None) -> Observation: ...

    def observe(self) -> Observation: ...

    def legal_mask(self) -> np.ndarray:
        """int8 array (n_actions,) from the app's rule filter; 1 = legal."""
        ...

    def step(self, action: int) -> StepResult: ...

    def set_instruction(self, text: str | None) -> None:
        """Replace the language task (None restores the generated default)."""
        ...

    def set_goal(self, goal: Any) -> None: ...

    def parse_action(self, text: str) -> int:
        """Action name or index as typed by a human -> action index. Raises ValueError."""
        ...

    def describe(self) -> dict[str, Any]:
        """Ground-truth facts for Q&A and logs (position, goal, visible terrain...)."""
        ...
