"""VLA output -> legal robot action. Two mappers, chosen by ``policy.action_mode``.

``TokenActionMapper`` (main path, fine-tuned model): each robot action owns one reserved token.
OpenVLA's ``ActionTokenizer`` maps bin ``d`` (1..256) of an action dimension to token id
``vocab_size - d``. We treat our action as a single dimension with bins ``d = action + 1``, so
action ``a`` is token ``vocab_size - (a + 1)`` and the official tokenizer, fed the bin centre
from ``action_to_bin_center``, produces exactly the same token. Decoding restricts the logits
to these 17 tokens and masks illegal ones (constrained decoding), so the model cannot emit an
illegal action. Whether its unconstrained argmax was illegal is still recorded.

``ZeroShotActionMapper`` (baseline only): projects the pretrained model's 7-DoF end-effector
delta (x, y, z, roll, pitch, yaw, gripper) onto our action set and clamps to the nearest legal
action. Clamping counts are kept so evaluation can report them.
"""

from dataclasses import dataclass, field

import numpy as np

from apps.robot_grid.rules import (
    ACTION_NAMES,
    CLIMB,
    CRAWL,
    DIRECTION_NAMES,
    JUMP,
    KINDS,
    N_ACTIONS,
    WAIT,
    WALK,
)
from core.embodied.types import Decision

OPENVLA_BINS = 256  # bins per action dimension in OpenVLA's ActionTokenizer
LLAMA2_VOCAB_SIZE = 32000  # tokenizer.vocab_size of openvla/openvla-7b (Llama-2 tokenizer)


def action_to_bin_center(action: int, n_bins: int = OPENVLA_BINS) -> float:
    """Continuous value in [-1, 1] that OpenVLA's ActionTokenizer discretizes to bin action+1."""
    edges = np.linspace(-1.0, 1.0, n_bins)
    return float((edges[action] + edges[action + 1]) / 2)


def parse_action(text: str) -> int:
    """'walk north', 'climb e', 'jump up', '3', 'wait' -> action index. Raises ValueError."""
    text = text.strip().lower()
    if text.isdigit() and int(text) < N_ACTIONS:
        return int(text)
    if text in ("wait", "stay", "noop", "no-op"):
        return WAIT
    aliases = {
        "up": "north",
        "right": "east",
        "down": "south",
        "left": "west",
        "n": "north",
        "e": "east",
        "s": "south",
        "w": "west",
    }
    parts = text.split()
    if len(parts) == 2:
        kind, direction = parts[0], aliases.get(parts[1], parts[1])
        if kind in KINDS and direction in DIRECTION_NAMES:
            return KINDS.index(kind) * len(DIRECTION_NAMES) + DIRECTION_NAMES.index(direction)
    raise ValueError(f"unknown action '{text}'; try e.g. 'walk north', 'climb east', 'wait'")


class TokenActionMapper:
    """Constrained decoding over one reserved token per action."""

    n_actions = N_ACTIONS
    action_names = ACTION_NAMES

    def __init__(self, vocab_size: int = LLAMA2_VOCAB_SIZE) -> None:
        self.vocab_size = vocab_size
        self.token_ids = np.array([self.token_for(a) for a in range(N_ACTIONS)], dtype=np.int64)

    def token_for(self, action: int) -> int:
        return self.vocab_size - (action + 1)

    def action_for(self, token_id: int) -> int | None:
        a = self.vocab_size - int(token_id) - 1
        return a if 0 <= a < N_ACTIONS else None

    def to_env_action(self, vla_output: np.ndarray, legal_mask: np.ndarray) -> Decision:
        """``vla_output``: next-token logits over the full vocab (V,) or over our actions (17,)."""
        logits = np.asarray(vla_output, dtype=np.float64)
        scores = logits[self.token_ids] if logits.shape[0] != N_ACTIONS else logits
        best_any = int(np.argmax(scores))
        legal = np.asarray(legal_mask, dtype=bool)
        constrained = np.where(legal, scores, -np.inf)
        action = int(np.argmax(constrained))
        illegal_attempt = not legal[best_any]
        return Decision(
            action=action,
            illegal_attempt=illegal_attempt,
            info={"unconstrained_action": best_any, "scores": scores.astype(np.float32)},
        )


@dataclass
class ZeroShotThresholds:
    """How a 7-DoF end-effector delta is read as a locomotion action (tunable in config)."""

    min_translation: float = 1e-3  # below this |(dx, dy)| the robot waits
    climb_z: float = 0.004  # upward z -> climb
    jump_z: float = 0.012  # strong upward z -> jump
    crawl_gripper: float = 0.5  # gripper closing (< threshold) -> crawl


@dataclass
class ZeroShotActionMapper:
    """Projects OpenVLA's pretrained 7-DoF output onto the robot action set, then clamps.

    Frame: the image is egocentric with north up, so +x (forward) = north, +y (left) = west,
    following the BridgeData end-effector convention. This is a deliberately crude baseline.
    """

    thresholds: ZeroShotThresholds = field(default_factory=ZeroShotThresholds)
    n_calls: int = 0
    n_clamped: int = 0
    n_actions: int = N_ACTIONS
    action_names: tuple[str, ...] = ACTION_NAMES

    def project(self, action7: np.ndarray) -> int:
        """Raw projection, ignoring legality."""
        dx, dy, dz = (float(v) for v in action7[:3])
        gripper = float(action7[6]) if len(action7) > 6 else 1.0
        t = self.thresholds
        if np.hypot(dx, dy) < t.min_translation and dz < t.climb_z:
            return WAIT
        if abs(dx) >= abs(dy):
            direction = DIRECTION_NAMES.index("north" if dx > 0 else "south")
        else:
            direction = DIRECTION_NAMES.index("west" if dy > 0 else "east")
        if dz >= t.jump_z:
            kind = JUMP
        elif dz >= t.climb_z:
            kind = CLIMB
        elif gripper < t.crawl_gripper:
            kind = CRAWL
        else:
            kind = WALK
        return kind * len(DIRECTION_NAMES) + direction

    @staticmethod
    def nearest_legal(action: int, legal_mask: np.ndarray) -> int:
        """Same direction with another verb, else same verb in another direction, else wait.

        Kind preference after the requested one: walk, crawl, climb, jump (cheapest first).
        """
        if legal_mask[action]:
            return action
        if action != WAIT:
            kind, direction = divmod(action, len(DIRECTION_NAMES))
            for k in (WALK, CRAWL, CLIMB, JUMP):
                cand = k * len(DIRECTION_NAMES) + direction
                if legal_mask[cand]:
                    return cand
            for d in range(len(DIRECTION_NAMES)):
                cand = kind * len(DIRECTION_NAMES) + d
                if legal_mask[cand]:
                    return cand
        return WAIT  # always legal

    def to_env_action(self, vla_output: np.ndarray, legal_mask: np.ndarray) -> Decision:
        raw = self.project(np.asarray(vla_output))
        action = self.nearest_legal(raw, np.asarray(legal_mask, dtype=bool))
        clamped = action != raw
        self.n_calls += 1
        self.n_clamped += int(clamped)
        return Decision(
            action=action,
            illegal_attempt=clamped,
            clamped=clamped,
            info={"raw_action": raw, "vla_output": np.asarray(vla_output, np.float32)},
        )

    @property
    def clamp_rate(self) -> float:
        return self.n_clamped / self.n_calls if self.n_calls else 0.0
