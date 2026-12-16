import numpy as np
import pytest

pytest.importorskip("mujoco")

from apps.robot_grid.expert import AStarExpert  # noqa: E402
from apps.robot_grid.policies.action_log import LogRulesPolicy, parse_log_actions  # noqa: E402
from apps.robot_grid.rules import ACTION_NAMES, BIG_ROCK, CLIMB, JUMP, WAIT, WALK  # noqa: E402
from apps.robot_sim3d.env import RobotSim3DEnv  # noqa: E402
from apps.robot_sim3d.multi import MultiRobotSim3DEnv, agent_observation  # noqa: E402
from apps.robot_sim3d.role import Sim3DRole  # noqa: E402
from apps.robot_sim3d.rules import Sim3DCosts, Sim3DRuleFilter  # noqa: E402
from apps.robot_sim3d.terrain import Terrain3D  # noqa: E402
from core.interfaces.env_api import EVAL_SEED_START, check_env_contract  # noqa: E402

EAST = 1  # direction index


def flat(types=None, ground=None, rock=None, shape=(3, 5)):
    t = np.zeros(shape, dtype=int) if types is None else np.asarray(types)
    g = np.zeros(shape) if ground is None else np.asarray(ground, dtype=float)
    r = np.zeros(shape) if rock is None else np.asarray(rock, dtype=float)
    return Terrain3D(t, g, r)


def act(kind, d=EAST):
    return kind * 4 + d


def test_height_rules():
    rules = Sim3DRuleFilter(Sim3DCosts())
    ground = np.zeros((3, 5))
    ground[1, 2] = 0.2  # small step: walkable
    ground[1, 3] = 0.6  # ledge: climb only
    t = flat(ground=ground)
    assert rules.outcome(t, (1, 1), act(WALK)) is not None
    assert rules.outcome(t, (1, 2), act(WALK)) is None  # +0.4 too high to walk
    climb = rules.outcome(t, (1, 2), act(CLIMB))
    assert climb is not None and climb.dh == pytest.approx(0.4)
    assert rules.outcome(t, (1, 1), act(CLIMB)) is None  # step too small to need a climb


def test_boulders_and_blocked_cells():
    rules = Sim3DRuleFilter(Sim3DCosts())
    types = np.zeros((3, 5), dtype=int)
    types[1, 2] = BIG_ROCK
    rock = np.zeros((3, 5))
    rock[1, 2] = 0.5
    t = flat(types=types, rock=rock)
    assert rules.outcome(t, (1, 1), act(WALK)) is None
    assert rules.outcome(t, (1, 1), act(CLIMB)) is not None
    assert rules.outcome(t, (1, 1), act(JUMP)) is not None  # 0.5 m boulder can be cleared
    t.blocked = {(1, 3)}
    assert rules.outcome(t, (1, 1), act(JUMP)) is None  # a teammate on the landing cell
    assert rules.outcome(t, (1, 1), WAIT) is not None


def test_env_contract():
    check_env_contract(RobotSim3DEnv())


def test_physics_follows_the_rules():
    env = RobotSim3DEnv(physics=True)
    expert = AStarExpert(env)
    for s in range(3):
        env.reset(options={"scenario_seed": EVAL_SEED_START + s})
        while True:
            _, _, term, trunc, info = env.step(expert.next_action())
            assert not info.get("physics_mismatch")
            if term or trunc:
                assert info["is_success"]
                break


def test_role_action_log_is_text_only():
    role = Sim3DRole()
    obs = role.reset(scenario_seed=EVAL_SEED_START)
    assert obs.image is None and obs.embodiment == "robot_sim3d"
    legal = [ACTION_NAMES[a] for a in np.flatnonzero(role.legal_mask())]
    assert [a["name"] for a in parse_log_actions(obs.action_log)] == legal
    policy, wins = LogRulesPolicy(), 0
    for s in range(20):
        obs = role.reset(scenario_seed=EVAL_SEED_START + s)
        while True:
            res = role.step(policy.act(obs, role.legal_mask()).action)
            obs = res.obs
            if res.done:
                wins += res.success
                break
    assert wins >= 14


def test_multi_robot_api_and_no_collisions():
    from pettingzoo.test import parallel_api_test

    parallel_api_test(MultiRobotSim3DEnv(), num_cycles=100)
    env = MultiRobotSim3DEnv(n_robots=3)
    obs, _ = env.reset(options={"scenario_seed": EVAL_SEED_START})
    o = agent_observation(env, 0, obs["robot_0"])
    assert "Team: robot_1" in o.action_log
    while env.agents:
        acts = {a: AStarExpert(env.view(env.idx(a))).next_action() for a in env.agents}
        env.step(acts)
        cells = [r.pos for r in env.robots]
        assert len(set(cells)) == len(cells)
    assert all(r.success for r in env.robots)


def test_group_goal_gives_distinct_cells():
    env = MultiRobotSim3DEnv(n_robots=3)
    env.reset(options={"scenario_seed": EVAL_SEED_START + 1})
    goals = env.set_group_goal((6, 6))
    assert len(set(goals.values())) == 3
    assert all(abs(g[0] - 6) + abs(g[1] - 6) <= 3 for g in goals.values())
