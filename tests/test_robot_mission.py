"""Rover team missions: human command -> task -> allocation -> rovers -> mission complete."""

import json

import numpy as np
import pytest

pytest.importorskip("mujoco")

from apps.robot_grid.rules import WAIT  # noqa: E402
from apps.robot_sim3d.mission import (  # noqa: E402
    RoverTeamRole,
    TeamAStarPolicy,
    allocate_sites,
    make_agent_policy,
)
from apps.robot_sim3d.multi import MultiRobotSim3DEnv  # noqa: E402
from core.embodied.team import TeamRole  # noqa: E402
from core.embodied.types import Instruction, Intervention, InterventionKind, Question  # noqa: E402
from core.hci.team import TeamHCIController  # noqa: E402
from core.interfaces.env_api import EVAL_SEED_START  # noqa: E402

SEED = EVAL_SEED_START


def controller(log_path=None, allocation="balanced") -> TeamHCIController:
    role = RoverTeamRole(allocation=allocation)
    ctl = TeamHCIController(role, lambda i: TeamAStarPolicy(role, i), log_path=log_path)
    ctl.reset(SEED)
    return ctl


def free_cells(role: RoverTeamRole, k: int) -> list[tuple[int, int]]:
    from apps.robot_sim3d.eval_missions import random_cells

    return random_cells(role, np.random.default_rng(0), k)


def text(cells) -> str:
    return ", ".join(f"{r} {c}" for r, c in cells)


# ------------------------------------------------------------------ parsing


@pytest.mark.parametrize(
    "words, kind, agents, targets",
    [
        ("survey 2 3, 9 9 and 4 10", "survey", (), ((2, 3), (9, 9), (4, 10))),
        ("Visit (1, 1) and (5, 6)", "survey", (), ((1, 1), (5, 6))),
        ("rover 1 go to 3 4", "goto", (1,), ((3, 4),)),
        ("r2 head to (7, 8)", "goto", (2,), ((7, 8),)),
        ("rovers 0 and 2 return", "return", (0, 2), ()),
        ("rover 2 stop", "stop", (2,), ()),
        ("all stop", "stop", (), ()),
        ("everyone regroup at 6 6", "regroup", (), ((6, 6),)),
        ("go to 5 5", "regroup", (), ((5, 5),)),  # a whole team can't share one cell
        ("spread out", "spread", (), ()),
        ("robots 0 and 1 survey 2 2, 8 8", "survey", (0, 1), ((2, 2), (8, 8))),
    ],
)
def test_parse_command(words, kind, agents, targets):
    role = RoverTeamRole()
    role.reset(SEED)
    task = role.parse_command(words)
    assert (task.kind, task.agents, task.targets) == (kind, agents, targets)


@pytest.mark.parametrize("words", ["make me a sandwich", "survey 2 3 4", "rover 7 stop", "go to"])
def test_parse_command_rejects(words):
    role = RoverTeamRole()
    role.reset(SEED)
    with pytest.raises(ValueError):
        role.parse_command(words)


def test_role_satisfies_protocol():
    assert isinstance(RoverTeamRole(), TeamRole)


# ------------------------------------------------------------------ allocation


def test_allocation_splits_by_proximity_and_balances():
    starts = {0: (0, 0), 1: (11, 11)}
    sites = [(1, 1), (0, 2), (10, 10), (11, 9)]
    routes = allocate_sites(starts, sites)
    assert sorted(routes[0]) == [(0, 2), (1, 1)]
    assert sorted(routes[1]) == [(10, 10), (11, 9)]
    # Neighbours, sites in opposite directions: one each beats one rover doing both.
    routes = allocate_sites({0: (5, 5), 1: (5, 6)}, [(5, 0), (5, 11)])
    assert routes == {0: [(5, 0)], 1: [(5, 11)]}


# ------------------------------------------------------------------ env mission mode


def test_mission_mode_env_keeps_robots_active():
    env = MultiRobotSim3DEnv(park_at_goal=False)
    env.reset(options={"scenario_seed": SEED})
    r0 = env.robots[0]
    env.set_goal(0, r0.pos)  # already there: no bonus, not done
    obs, rew, term, trunc, info = env.step({a: WAIT for a in env.agents})
    assert not term["robot_0"] and "reached_goal" not in info["robot_0"]
    # Default (Phase 3 eval) behaviour is unchanged: arriving parks the robot.
    assert MultiRobotSim3DEnv().park_at_goal


# ------------------------------------------------------------------ missions end to end


def test_survey_mission_visits_every_site_once():
    ctl = controller()
    role = ctl.role
    sites = free_cells(role, 5)
    resp = ctl.submit(Instruction("survey " + text(sites)))
    assert resp.ok, resp.message
    routes = [c for a in resp.data.values() for c in a.route]
    assert sorted(routes) == sorted(sites)  # a partition: every site to exactly one rover
    ctl.run()
    assert ctl.mission_complete
    assert sorted(c for c, _ in role.visited) == sorted(sites)
    assert role.describe()["mission_state"] == "complete"


@pytest.mark.parametrize("cmd", ["spread out", "regroup at 6 6", "rover 1 go to {cell}"])
def test_other_missions_complete(cmd):
    ctl = controller()
    cell = text(free_cells(ctl.role, 1))
    assert ctl.command(cmd.format(cell=cell)).ok
    ctl.run()
    assert ctl.mission_complete


def test_breakdown_hands_sites_to_teammates():
    ctl = controller()
    role = ctl.role
    plan = ctl.command("survey " + text(free_cells(role, 6))).data
    victim = max(plan, key=lambda i: len(plan[i].route))
    role.env.robots[victim].energy = 0.0
    rec = ctl.tick()
    assert any(f"robot_{victim} stopped" in e for e in rec.events)
    assert any("takes over" in e for e in rec.events)
    ctl.run()
    assert ctl.mission_complete


def test_side_order_mid_survey_reassigns_its_sites():
    ctl = controller()
    role = ctl.role
    plan = ctl.command("survey " + text(free_cells(role, 6))).data
    busy = max(plan, key=lambda i: len(plan[i].route))
    resp = ctl.command(f"rover {busy} stop")
    assert resp.ok and role.is_idle(busy)
    assert role.task.kind == "survey"  # still the team mission
    ctl.run()
    assert ctl.mission_complete
    assert all(i != busy for _, i in role.visited)


def test_new_team_command_replaces_mission():
    ctl = controller()
    ctl.command("survey " + text(free_cells(ctl.role, 4)))
    ctl.run(2)
    assert ctl.command("regroup at 6 6").ok
    assert ctl.role.task.kind == "regroup" and not ctl.role.pending_sites
    ctl.run()
    assert ctl.mission_complete


def test_invalid_targets_rejected():
    ctl = controller()
    assert not ctl.command("rover 0 go to 40 40").ok
    env = ctl.role.env
    rock = tuple(int(x) for x in np.argwhere(env.terrain.types == 3)[0])
    assert not ctl.command(f"rover 0 go to {rock[0]} {rock[1]}").ok
    assert ctl.command(f"regroup at {rock[0]} {rock[1]}").ok  # meeting point may be a boulder


# ------------------------------------------------------------------ HCI


def test_override_is_per_rover_and_rule_checked():
    ctl = controller()
    ctl.command("spread out")
    assert not ctl.submit(Intervention(InterventionKind.OVERRIDE, action="wait")).ok
    mask = ctl.role.legal_mask(1)
    illegal = int(np.flatnonzero(mask == 0)[0])
    assert not ctl.submit(Intervention(InterventionKind.OVERRIDE, action=illegal), agent=1).ok
    assert ctl.submit(Intervention(InterventionKind.OVERRIDE, action="wait"), agent=1).ok
    rec = ctl.tick()
    assert rec.actions[1] == "wait" and rec.sources[1] == "override"


def test_pause_step_and_set_goal():
    ctl = controller()
    ctl.command("spread out")
    ctl.submit(Intervention(InterventionKind.PAUSE))
    assert ctl.tick() is None
    ctl.submit(Intervention(InterventionKind.STEP))
    assert ctl.tick() is not None and ctl.tick() is None
    cell = free_cells(ctl.role, 1)[0]
    r = ctl.submit(Intervention(InterventionKind.SET_GOAL, goal=f"{cell[0]} {cell[1]}"), agent=2)
    assert r.ok and ctl.role.routes[2][0] == cell


def test_team_questions():
    ctl = controller()
    ctl.command("survey " + text(free_cells(ctl.role, 3)))
    split = ctl.submit(Question("how did you split the work?")).message
    assert "robot_0" in split and "route" in split
    ctl.run()
    progress = ctl.submit(Question("how is the survey going?")).message
    assert "complete" in progress
    mine = ctl.submit(Question("where are you?"), agent=1).message
    assert str(ctl.role.env.robots[1].pos) in mine


def test_intervention_log(tmp_path):
    log = tmp_path / "team.jsonl"
    ctl = controller(log_path=log)
    ctl.command("spread out")
    ctl.command("make me a sandwich")
    kinds = [json.loads(line)["kind"] for line in log.read_text(encoding="utf-8").splitlines()]
    assert kinds == ["command", "command_rejected"]


def test_every_backend_runs_as_rover_policy():
    import apps.robot_grid.policies  # noqa: F401

    role = RoverTeamRole()
    for backend in ("mock", "log_rules", "astar"):
        ctl = TeamHCIController(
            role, lambda i, b=backend: make_agent_policy({"backend": b}, role, i)
        )
        ctl.reset(SEED)
        ctl.command("spread out")
        assert ctl.run(5)
