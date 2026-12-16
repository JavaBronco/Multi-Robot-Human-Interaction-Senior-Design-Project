"""``MockVLAPolicy``: CPU-only stand-in for OpenVLA, no model download."""

import numpy as np

from apps.robot_grid.action_mapping import TokenActionMapper
from apps.robot_grid.rules import DIRECTIONS, JUMP, KINDS, N_ACTIONS, WAIT
from core.embodied.agent_policy import register_policy
from core.embodied.types import Decision, Observation


class MockVLAPolicy:
    """Produces fake next-token logits and decodes them through ``TokenActionMapper``.

    ``mode="random"``: random logits. ``mode="greedy"``: favours moves that reduce the distance
    to the goal (from ``obs.status``), so episodes usually succeed. Either way the full
    constrained-decoding path runs, including illegal-attempt bookkeeping.
    """

    name = "mock"

    def __init__(self, mode: str = "greedy", seed: int = 0, illegal_bias: float = 0.0) -> None:
        if mode not in ("random", "greedy"):
            raise ValueError(f"mode must be 'random' or 'greedy', got {mode}")
        self.mode, self.seed, self.illegal_bias = mode, seed, illegal_bias
        self.mapper = TokenActionMapper()
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def logits(self, obs: Observation) -> np.ndarray:
        noise = self.rng.normal(0, 0.1 if self.mode == "greedy" else 1.0, N_ACTIONS)
        if self.mode == "random":
            return noise
        drow, dcol = obs.status["goal_drow"], obs.status["goal_dcol"]
        scores = np.full(N_ACTIONS, -1.0) + noise
        for a in range(WAIT):
            kind, d = divmod(a, len(DIRECTIONS))
            dist = 2 if kind == JUMP else 1
            step = (DIRECTIONS[d][0] * dist, DIRECTIONS[d][1] * dist)
            gain = (abs(drow) + abs(dcol)) - (abs(drow - step[0]) + abs(dcol - step[1]))
            cost = {"walk": 1.0, "crawl": 2.0, "climb": 4.0, "jump": 3.0}[KINDS[kind]]
            scores[a] += 2.0 * gain - 0.3 * cost
        return scores

    def act(self, obs: Observation, legal_mask: np.ndarray) -> Decision:
        logits = self.logits(obs)
        if self.illegal_bias:  # testing aid: push probability mass onto illegal actions
            logits = logits + self.illegal_bias * (1 - np.asarray(legal_mask, dtype=float))
        return self.mapper.to_env_action(logits, legal_mask)


@register_policy("mock")
def make_mock(mode: str = "greedy", seed: int = 0, illegal_bias: float = 0.0, **_) -> MockVLAPolicy:
    return MockVLAPolicy(mode, seed, illegal_bias)
