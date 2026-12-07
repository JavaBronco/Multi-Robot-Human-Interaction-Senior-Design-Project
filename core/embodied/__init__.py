"""Embodiment-agnostic interfaces for the VLA + Unified HCI architecture (no app imports)."""

from core.embodied.action_log import (
    ActionCandidate,
    ActionLogMapper,
    format_action_log,
    legal_candidates,
)
from core.embodied.action_mapper import ActionMapper
from core.embodied.agent_policy import (
    AgentPolicy,
    check_decision,
    make_policy,
    register_policy,
    registered_backends,
)
from core.embodied.agent_role import AgentRole, StepResult
from core.embodied.types import (
    Decision,
    HCIEvent,
    Instruction,
    Intervention,
    InterventionKind,
    Observation,
    Question,
)

__all__ = [
    "ActionCandidate",
    "ActionLogMapper",
    "format_action_log",
    "legal_candidates",
    "ActionMapper",
    "AgentPolicy",
    "AgentRole",
    "Decision",
    "HCIEvent",
    "Instruction",
    "Intervention",
    "InterventionKind",
    "Observation",
    "Question",
    "StepResult",
    "check_decision",
    "make_policy",
    "register_policy",
    "registered_backends",
]
