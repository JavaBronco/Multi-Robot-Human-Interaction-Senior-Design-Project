"""Embodiment-specific translation from VLA output to a discrete, legal env action."""

from typing import Any, Protocol, runtime_checkable

import numpy as np

from core.embodied.types import Decision


@runtime_checkable
class ActionMapper(Protocol):
    """Turns a VLA backbone's output into one legal action of a single embodiment.

    The app's ``RuleFilter`` stays the single source of truth for legality: the mapper only
    receives its mask and must never return an action the mask forbids.

    Robot implementations: ``apps.robot_grid.action_mapping``. A Pokémon/NPC adapter would map
    reserved action tokens to game controls (move 1-4, switch, menu buttons...) the same way and
    mask them with the battle rule filter.
    """

    n_actions: int
    action_names: tuple[str, ...]

    def to_env_action(self, vla_output: Any, legal_mask: np.ndarray) -> Decision:
        """Map raw model output (logits, continuous vector...) to a legal action."""
        ...
