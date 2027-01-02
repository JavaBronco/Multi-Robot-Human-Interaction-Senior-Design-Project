import json

import numpy as np

import apps.robot_grid.policies  # noqa: F401
from apps.robot_grid.role import RobotRole
from apps.robot_grid.rules import BIG_ROCK, CLIMB, WAIT
from core.embodied import (
    AgentPolicy,
    AgentRole,
    Instruction,
    Intervention,
    InterventionKind,
    Question,
    make_policy,
)
from core.hci.controller import HCIController
from core.interfaces.env_api import EVAL_SEED_START

P = InterventionKind


def make_ctl(tmp_path=None, backend="mock"):
    role = RobotRole()
    log = tmp_path / "iv.jsonl" if tmp_path else None
    ctl = HCIController(role, make_policy({"backend": backend}, role=role), log_path=log)
    ctl.reset(EVAL_SEED_START)
    return ctl


def test_protocols_are_satisfied():
    ctl = make_ctl()
    assert isinstance(ctl.role, AgentRole) and isinstance(ctl.policy, AgentPolicy)


def test_pause_step_resume():
    ctl = make_ctl()
    ctl.submit(Intervention(P.PAUSE))
    assert ctl.tick() is None and ctl.run() == []
    ctl.submit(Intervention(P.STEP))
    assert ctl.tick() is not None and ctl.tick() is None
    ctl.submit(Intervention(P.RESUME))
    ctl.run()
    assert ctl.done


def test_override_is_rule_checked_and_logged(tmp_path):
    ctl = make_ctl(tmp_path)
    mask = ctl.role.legal_mask()
    illegal = int(np.flatnonzero(mask == 0)[0])
    resp = ctl.submit(Intervention(P.OVERRIDE, action=illegal))
    assert not resp.ok and "illegal" in resp.message
    assert not ctl.submit(Intervention(P.OVERRIDE, action="fly north")).ok
    assert ctl.submit(Intervention(P.OVERRIDE, action="wait")).ok
    rec = ctl.tick()
    assert rec.action == WAIT and rec.source == "override"
    text = (tmp_path / "iv.jsonl").read_text(encoding="utf-8")
    lines = [json.loads(x) for x in text.splitlines()]
    executed = [x for x in lines if x["kind"] == "override_executed"]
    assert executed and executed[0]["action"] == "wait" and "policy_action" in executed[0]


def test_set_goal_and_instruction_mid_episode():
    ctl = make_ctl(backend="astar")
    ctl.run(1)
    env = ctl.role.env
    target = next(
        (int(r), int(c))
        for r, c in np.argwhere(env.grid != BIG_ROCK)
        if (r, c) not in (env.pos, env.goal)
    )
    assert ctl.submit(Intervention(P.SET_GOAL, goal=f"{target[0]} {target[1]}")).ok
    assert env.goal == target
    assert not ctl.submit(Intervention(P.SET_GOAL, goal=(99, 99))).ok
    assert ctl.submit(Instruction("Go around the rocks.")).ok
    assert ctl.obs.instruction.startswith("Go around the rocks.")
    ctl.run()
    assert ctl.success and env.pos == target
    kinds = [x["kind"] for x in ctl.interventions]
    assert kinds == ["set_goal", "instruction"]


def test_questions_are_answered_from_state():
    ctl = make_ctl()
    assert "100%" in ctl.submit(Question("How much energy is left?")).message
    assert "haven't" in ctl.submit(Question("why did you do that?")).message
    rec = ctl.tick()
    answer = ctl.submit(Question("Why did you do that?")).message
    assert rec.action_name in answer
    seen = ctl.submit(Question("What do you see?")).message
    assert ctl.obs.status["goal_direction"] in seen
    assert len(ctl.qa_log) == 4


def test_illegal_attempts_are_masked_and_counted():
    role = RobotRole()
    ctl = HCIController(role, make_policy({"backend": "mock", "illegal_bias": 50.0}, role=role))
    ctl.reset(EVAL_SEED_START)
    for rec in ctl.run(10):
        assert rec.info["legal_before"] and rec.action_name in rec.info["legal_before"]
    assert any(r.illegal_attempt for r in ctl.records)


def test_climb_override_when_rock_adjacent():
    ctl = make_ctl()
    env = ctl.role.env
    env.pos = (4, 4)
    env.grid[3, 4] = BIG_ROCK
    ctl.role._raw = env._obs()
    assert ctl.submit(Intervention(P.OVERRIDE, action="climb north")).ok
    assert ctl.tick().action == CLIMB * 4
