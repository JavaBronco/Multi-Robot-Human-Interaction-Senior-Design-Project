"""The shared *action log*: one text input format for every embodiment (robot and Pokémon).

Instead of a screenshot, the policy reads a short log built from the app's rule filter:

    Embodiment: robot_sim3d
    Task: Reach the goal 3 cells north and 2 cells east.
    Status: energy 31/40, health 5/5, goal 3 north 2 east (distance 5), step 4
    Recent: walk north (ok); climb east (ok)
    Legal actions:
     1. walk north (soil, energy 1.0, goal distance 4)
     2. crawl north (soil, energy 2.0, goal distance 4)
     3. wait
    Answer with the number of one legal action.

Why: the rule filter already knows every legal move and what it costs, so listing them is
cheaper and more reliable than asking a vision model to infer them from pixels, and the robot
and the Pokémon battle app can then feed *one* model the same way. Images stay optional.

Numbering is fixed by the mask: legal actions are listed in ascending index order and numbered
from 1. Anyone holding the mask can rebuild the list, so a model's answer ("3", "3. climb east",
or just "climb east") maps back to an env action without extra state.

Nothing here imports an app. An app provides per-action ``effects`` (terrain, energy, damage,
type effectiveness, PP...) through ``ActionCandidate``; everything else is shared.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.embodied.types import Decision

LOG_VERSION = "action-log/v1"


@dataclass(frozen=True)
class ActionCandidate:
    """One legal action as the policy sees it.

    Attributes:
        action: Index in the embodiment's discrete action space.
        name: Human-readable name, e.g. "climb east" or "use Thunderbolt".
        effects: Predicted consequences from the rule filter, shown in the log in insertion
            order, e.g. {"terrain": "sand", "energy": 2.0, "damage": 1.0}.
    """

    action: int
    name: str
    effects: Mapping[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        if not self.effects:
            return self.name
        parts = []
        for k, v in self.effects.items():
            if isinstance(v, float):
                v = f"{v:.1f}"
            parts.append(str(v) if k in ("terrain", "note") else f"{k.replace('_', ' ')} {v}")
        return f"{self.name} ({', '.join(parts)})"


def legal_candidates(
    legal_mask: np.ndarray,
    action_names: Sequence[str],
    effects: Mapping[int, Mapping[str, Any]] | None = None,
) -> tuple[ActionCandidate, ...]:
    """Candidates for every legal action, in index order (the canonical numbering)."""
    effects = effects or {}
    return tuple(
        ActionCandidate(int(a), action_names[a], effects.get(int(a), {}))
        for a in np.flatnonzero(legal_mask)
    )


def format_action_log(
    candidates: Sequence[ActionCandidate],
    *,
    embodiment: str,
    task: str,
    status_text: str = "",
    history: Sequence[str] = (),
    extra_sections: Mapping[str, str] | None = None,
) -> str:
    """Render the log text. ``extra_sections`` adds app-specific lines (e.g. "Teammates")."""
    lines = [f"Embodiment: {embodiment}", f"Task: {task}"]
    if status_text:
        lines.append(f"Status: {status_text}")
    for title, text in (extra_sections or {}).items():
        if text:
            lines.append(f"{title}: {text}")
    lines.append(f"Recent: {'; '.join(history) if history else 'none'}")
    lines.append("Legal actions:")
    lines += [f" {i}. {c.describe()}" for i, c in enumerate(candidates, start=1)]
    lines.append("Answer with the number of one legal action.")
    return "\n".join(lines)


_NUMBER = re.compile(r"\b(\d+)\b")


class ActionLogMapper:
    """Maps a model's answer to the log back to a legal env action.

    Accepts either text ("2", "Action 2: climb east", "climb east") or a score vector with one
    entry per candidate (e.g. the next-token logits of the tokens "1".."n"). An answer that
    matches no candidate is clamped to candidate 1 and flagged, mirroring the token mapper's
    ``illegal_attempt`` / ``clamped`` bookkeeping so evaluation can compare the two paths.
    """

    def __init__(self, action_names: Sequence[str]) -> None:
        self.action_names = tuple(action_names)
        self.n_actions = len(self.action_names)

    def candidates(self, legal_mask: np.ndarray) -> tuple[ActionCandidate, ...]:
        return legal_candidates(legal_mask, self.action_names)

    def to_env_action(self, vla_output: Any, legal_mask: np.ndarray) -> Decision:
        cands = self.candidates(legal_mask)
        if not cands:
            raise ValueError("legal mask has no legal action")
        if isinstance(vla_output, str):
            return self._from_text(vla_output, cands)
        scores = np.asarray(vla_output, dtype=float)
        if scores.shape != (len(cands),):
            raise ValueError(f"expected {len(cands)} candidate scores, got {scores.shape}")
        return Decision(cands[int(np.argmax(scores))].action, info={"choice": "scores"})

    def _from_text(self, text: str, cands: Sequence[ActionCandidate]) -> Decision:
        raw = text.strip().lower()
        m = _NUMBER.search(raw)
        if m and 1 <= int(m.group(1)) <= len(cands):
            return Decision(cands[int(m.group(1)) - 1].action, info={"answer": text})
        for c in sorted(cands, key=lambda c: -len(c.name)):  # longest name first
            if c.name.lower() in raw:
                return Decision(c.action, info={"answer": text})
        named_illegal = any(n.lower() in raw for n in self.action_names)
        return Decision(
            cands[0].action, illegal_attempt=named_illegal, clamped=True, info={"answer": text}
        )
