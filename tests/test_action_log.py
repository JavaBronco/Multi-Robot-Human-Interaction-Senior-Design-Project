import numpy as np
import pytest

from apps.robot_grid.policies.action_log import LogRulesPolicy, parse_log_actions
from apps.robot_grid.role import RobotRole
from apps.robot_grid.rules import ACTION_NAMES, WAIT
from core.embodied.action_log import ActionLogMapper, format_action_log, legal_candidates
from core.embodied.types import Observation
from core.interfaces.env_api import EVAL_SEED_START

NAMES = ("move a", "move b", "move c", "wait")


def test_numbering_follows_mask_order():
    mask = np.array([0, 1, 1, 1], dtype=np.int8)
    cands = legal_candidates(mask, NAMES, {2: {"energy": 2.0}})
    assert [c.action for c in cands] == [1, 2, 3]
    log = format_action_log(cands, embodiment="toy", task="t")
    assert " 1. move b" in log and " 2. move c (energy 2.0)" in log and " 3. wait" in log


@pytest.mark.parametrize(
    "answer,expected", [("2", 2), ("Action 1: move b", 1), ("I pick move c", 2), (" 3 ", 3)]
)
def test_mapper_parses_text(answer, expected):
    mask = np.array([0, 1, 1, 1], dtype=np.int8)
    d = ActionLogMapper(NAMES).to_env_action(answer, mask)
    assert d.action == expected and not d.clamped


def test_mapper_clamps_illegal_or_garbage():
    mask = np.array([0, 1, 1, 1], dtype=np.int8)
    m = ActionLogMapper(NAMES)
    illegal = m.to_env_action("move a", mask)  # named, but masked out
    assert illegal.action == 1 and illegal.clamped and illegal.illegal_attempt
    garbage = m.to_env_action("banana", mask)
    assert garbage.clamped and not garbage.illegal_attempt
    assert m.to_env_action("9", mask).clamped  # number outside the list


def test_mapper_scores():
    mask = np.array([1, 0, 1, 1], dtype=np.int8)
    assert ActionLogMapper(NAMES).to_env_action([0.1, 0.9, 0.0], mask).action == 2


def test_observation_without_image():
    obs = Observation(image=None, instruction="x", status={}, embodiment="toy")
    assert obs.image is None


def test_robot_log_lists_exactly_the_legal_actions():
    role = RobotRole(seed=0)
    obs = role.reset(scenario_seed=EVAL_SEED_START + 1)
    legal = [ACTION_NAMES[a] for a in np.flatnonzero(role.legal_mask())]
    assert [a["name"] for a in parse_log_actions(obs.action_log)] == legal
    assert [c.action for c in obs.actions] == list(np.flatnonzero(role.legal_mask()))
    obs = role.step(WAIT).obs
    assert obs.history == ("wait (ok)",) and "Recent: wait (ok)" in obs.action_log


def test_text_only_policy_solves_held_out_maps():
    role, policy, wins = RobotRole(seed=0), LogRulesPolicy(), 0
    for s in range(30):
        obs = role.reset(scenario_seed=EVAL_SEED_START + s)
        for _ in range(64):
            res = role.step(policy.act(obs, role.legal_mask()).action)
            obs = res.obs
            if res.done:
                wins += res.success
                break
    assert wins >= 27
