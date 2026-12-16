"""Robot side of the shared action log (``core.embodied.action_log``).

Works for any robot env that exposes ``candidate_effects()``, ``goal``, ``pos``, ``energy``,
``health`` and their maxima: the 2D grid (Phase 1), the 3D sim (Phase 2) and each robot of the
multi-robot env (Phase 3).
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from apps.robot_grid.rules import ACTION_NAMES
from core.embodied.action_log import ActionCandidate, format_action_log, legal_candidates


def goal_phrase(drow: int, dcol: int) -> str:
    parts = []
    if drow:
        parts.append(f"{abs(drow)} {'north' if drow < 0 else 'south'}")
    if dcol:
        parts.append(f"{abs(dcol)} {'east' if dcol > 0 else 'west'}")
    return " ".join(parts) if parts else "reached"


def robot_status_text(env: Any) -> str:
    drow, dcol = env.goal[0] - env.pos[0], env.goal[1] - env.pos[1]
    return (
        f"energy {max(env.energy, 0):.0f}/{env.max_energy:.0f}, "
        f"health {max(env.health, 0):.0f}/{env.max_health:.0f}, "
        f"goal {goal_phrase(drow, dcol)} (distance {abs(drow) + abs(dcol)}), step {env.steps}"
    )


def robot_candidates(env: Any, legal_mask: np.ndarray) -> tuple[ActionCandidate, ...]:
    return legal_candidates(legal_mask, ACTION_NAMES, env.candidate_effects())


def robot_action_log(
    env: Any,
    legal_mask: np.ndarray,
    task: str,
    embodiment: str,
    history: Sequence[str] = (),
    extra_sections: Mapping[str, str] | None = None,
) -> tuple[tuple[ActionCandidate, ...], str]:
    cands = robot_candidates(env, legal_mask)
    text = format_action_log(
        cands,
        embodiment=embodiment,
        task=task,
        status_text=robot_status_text(env),
        history=history,
        extra_sections=extra_sections,
    )
    return cands, text
