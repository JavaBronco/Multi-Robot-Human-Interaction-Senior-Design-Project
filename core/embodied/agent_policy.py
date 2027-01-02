"""``AgentPolicy``: anything that picks an action from an ``Observation``, chosen by config.

Named ``AgentPolicy`` to avoid clashing with ``core.agent.policy.Policy`` (the PPO
actor-critic network). Apps register backends; ``make_policy`` builds one from a config dict::

    policy:
      backend: mock          # or openvla, masked_ppo, astar ...
      seed: 0

A Pokémon/NPC app would register e.g. ``"pokemon_openvla"`` with an action mapper for game
controls; the HCI layer and evaluation code do not change.
"""

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import numpy as np

from core.embodied.types import Decision, Observation


@runtime_checkable
class AgentPolicy(Protocol):
    """Picks one legal action per step."""

    name: str

    def reset(self) -> None:
        """Called at the start of every episode."""
        ...

    def act(self, obs: Observation, legal_mask: np.ndarray) -> Decision:
        """Return a legal action (``legal_mask[decision.action] == 1``)."""
        ...


PolicyFactory = Callable[..., AgentPolicy]
_BACKENDS: dict[str, PolicyFactory] = {}


def register_policy(name: str) -> Callable[[PolicyFactory], PolicyFactory]:
    """Decorator: make a backend available to ``make_policy`` under ``name``."""

    def deco(factory: PolicyFactory) -> PolicyFactory:
        if name in _BACKENDS:
            raise KeyError(f"policy backend '{name}' registered twice")
        _BACKENDS[name] = factory
        return factory

    return deco


def make_policy(cfg: dict[str, Any], **context: Any) -> AgentPolicy:
    """Build the backend named by ``cfg["backend"]``.

    Remaining config keys are passed as keyword arguments, together with ``context`` (objects
    only known at runtime, such as the role/env an expert planner needs).
    """
    cfg = dict(cfg)
    name = cfg.pop("backend")
    if name not in _BACKENDS:
        raise KeyError(f"unknown policy backend '{name}'; registered: {sorted(_BACKENDS)}")
    return _BACKENDS[name](**cfg, **context)


def registered_backends() -> list[str]:
    return sorted(_BACKENDS)


def check_decision(decision: Decision, legal_mask: np.ndarray) -> None:
    """Raise if a backend broke the contract and returned an illegal action."""
    if not legal_mask[decision.action]:
        raise AssertionError(f"policy returned illegal action {decision.action}")
