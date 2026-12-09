"""Teams: several agents carrying out one task a human gave them.

The single-agent API (``AgentRole``) drives one robot. A ``TeamRole`` drives a group: the human
gives the *team* a command ("survey these three spots", "spread out", "regroup at 6 6"), the role
turns it into a ``TeamTask`` and splits it into one ``Assignment`` per agent (task allocation),
and each agent's policy then acts on its own ``Observation`` (decentralized execution: every
agent runs the same ``AgentPolicy`` on its own view).

Nothing here imports an app. The rovers implement it in ``apps.robot_sim3d.mission``; a
Pokémon/NPC team (e.g. a doubles battle with two trainers) would implement the same protocol.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from core.embodied.types import Observation


@dataclass(frozen=True)
class TeamTask:
    """A parsed human command for the team.

    Attributes:
        kind: Embodiment-specific task type, e.g. "survey", "regroup", "goto", "spread", "stop".
        text: The human's original words.
        agents: Which agents it applies to; empty means every active agent.
        targets: Task targets (map cells for rovers).
    """

    kind: str
    text: str
    agents: tuple[int, ...] = ()
    targets: tuple[Any, ...] = ()


@dataclass(frozen=True)
class Assignment:
    """One agent's share of a team task: an ordered route and the instruction it reads."""

    agent: int
    route: tuple[Any, ...]
    instruction: str


@dataclass
class TeamStepResult:
    """What happened after every active agent acted once."""

    obs: dict[int, Observation]
    rewards: dict[int, float]
    infos: dict[int, dict[str, Any]]
    events: list[str] = field(default_factory=list)  # e.g. "robot_1 visited (3, 4)"
    mission_complete: bool = False
    episode_over: bool = False  # every agent is out of energy/health, or time ran out


@runtime_checkable
class TeamRole(Protocol):
    """What the team HCI controller drives."""

    embodiment: str
    action_names: tuple[str, ...]
    wait_action: int  # what an idle agent does
    n_agents: int

    def reset(self, scenario_seed: int | None = None) -> dict[int, Observation]: ...

    def active_agents(self) -> list[int]:
        """Agents that can still act (not out of energy/health)."""
        ...

    def is_idle(self, agent: int) -> bool:
        """True when the agent has nothing left to do and should wait."""
        ...

    def observe(self, agent: int) -> Observation: ...

    def legal_mask(self, agent: int) -> np.ndarray: ...

    def step(self, actions: Mapping[int, int]) -> TeamStepResult: ...

    def parse_command(self, text: str) -> TeamTask:
        """Human words -> task. Raises ValueError with a hint when it can't understand."""
        ...

    def assign(self, task: TeamTask) -> dict[int, Assignment]:
        """Split the task among agents and start it. Raises ValueError if it's impossible."""
        ...

    def parse_action(self, text: str) -> int: ...

    def mission_complete(self) -> bool:
        """The current task is finished (every site visited / every agent at its target)."""
        ...

    def describe(self, agent: int | None = None) -> dict[str, Any]:
        """Ground truth for Q&A: the whole team (agent=None) or one agent."""
        ...
