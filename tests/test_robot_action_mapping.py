import numpy as np
import pytest

from apps.robot_grid.action_mapping import (
    TokenActionMapper,
    ZeroShotActionMapper,
    action_to_bin_center,
    parse_action,
)
from apps.robot_grid.rules import (
    ACTION_NAMES,
    BIG_ROCK,
    CLIMB,
    JUMP,
    N_ACTIONS,
    WAIT,
    WALK,
    GridRuleFilter,
    MoveCosts,
)


def test_wait_is_always_legal_and_free():
    rules = GridRuleFilter(MoveCosts())
    grid = np.full((3, 3), BIG_ROCK)
    grid[1, 1] = 0
    assert rules.mask((grid, (1, 1)))[WAIT] == 1
    out = rules.outcome(grid, (1, 1), WAIT)
    assert out.pos == (1, 1) and out.energy == 0 and out.damage == 0
    assert len(ACTION_NAMES) == N_ACTIONS == 17


def test_token_ids_match_openvla_action_tokenizer():
    m = TokenActionMapper(vocab_size=32000)
    edges = np.linspace(-1, 1, 256)
    for a in range(N_ACTIONS):
        assert 32000 - np.digitize(action_to_bin_center(a), edges) == m.token_for(a)
        assert m.action_for(m.token_for(a)) == a
    assert len(set(m.token_ids)) == N_ACTIONS and m.action_for(100) is None


def test_constrained_decoding_never_returns_illegal_action():
    m = TokenActionMapper(vocab_size=1000)
    rng = np.random.default_rng(0)
    for _ in range(200):
        logits = rng.normal(size=1000)
        mask = (rng.random(N_ACTIONS) > 0.5).astype(np.int8)
        mask[WAIT] = 1
        d = m.to_env_action(logits, mask)
        assert mask[d.action]
        best = int(np.argmax(logits[m.token_ids]))
        assert d.illegal_attempt == (not mask[best])


def test_constrained_decoding_picks_best_legal():
    m = TokenActionMapper()
    scores = np.zeros(N_ACTIONS)
    scores[CLIMB * 4] = 5.0  # illegal favourite
    scores[WALK * 4 + 1] = 3.0
    mask = np.zeros(N_ACTIONS, np.int8)
    mask[[WALK * 4 + 1, WAIT]] = 1
    d = m.to_env_action(scores, mask)
    assert d.action == WALK * 4 + 1 and d.illegal_attempt


def test_zero_shot_projection_and_clamping():
    m = ZeroShotActionMapper()
    north = WALK * 4 + 0
    assert m.project(np.array([0.01, 0, 0, 0, 0, 0, 1.0])) == north
    assert m.project(np.array([0, -0.01, 0, 0, 0, 0, 1.0])) == WALK * 4 + 1  # -y = east
    assert m.project(np.array([0.01, 0, 0.02, 0, 0, 0, 1.0])) == JUMP * 4 + 0
    assert m.project(np.zeros(7)) == WAIT
    mask = np.zeros(N_ACTIONS, np.int8)
    mask[[CLIMB * 4 + 0, WAIT]] = 1
    d = m.to_env_action(np.array([0.01, 0, 0, 0, 0, 0, 1.0]), mask)
    assert d.action == CLIMB * 4 + 0 and d.clamped  # same direction, legal verb
    mask[CLIMB * 4] = 0
    assert m.to_env_action(np.array([0.01, 0, 0, 0, 0, 0, 1.0]), mask).action == WAIT
    assert m.n_calls == 2 and m.clamp_rate == 1.0


def test_parse_action():
    assert parse_action("climb east") == CLIMB * 4 + 1
    assert parse_action("walk up") == WALK * 4
    assert parse_action("wait") == WAIT and parse_action("3") == 3
    with pytest.raises(ValueError):
        parse_action("fly north")
