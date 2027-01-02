"""CALVIN without its simulator or an arm model; the parts that need the simulator are skipped."""

import json

import numpy as np
import pytest

from apps.calvin import eval_calvin as ev
from apps.calvin.chains import PRACTICE, ROBOT_START, TEST, chains, fnv1, instruction, start_scene
from apps.calvin.context import CalvinContext
from apps.calvin.knowledge import calvin_knowledge, parse_step
from apps.calvin.movers import Smoother, prepare_image
from apps.calvin.verify_inputs import smallest_cover
from apps.libero.core_control import Collector, follow_rules


def reading(x=0.0, width=0.08):
    return {"robot0_eef_pos": np.array([x, 0.0, 0.5]), "robot0_eef_quat": np.array([0, 0, 0, 1.0]),
            "robot0_gripper_qpos": np.array([width / 2, -width / 2]),
            "robot_obs": ROBOT_START.copy(),
            "agentview_image": np.zeros((200, 200, 3), np.uint8),
            "wrist_image": np.zeros((84, 84, 3), np.uint8)}  # fmt: skip


class FakeSim:
    """Solves each task after `need` steps of the arm model; if `moving`, the arm travels 20 cm."""

    def __init__(self, need, moving=True):
        self.need, self.moving, self.n, self.x, self.hand = need, moving, 0, 0.0, 0

    def reset(self, scene):
        self.n, self.x = 0, 0.0
        return reading()

    def info(self):
        self.n = 0
        return {}

    def solved(self, task, start):
        return self.n >= self.need.get(task, 10**9)

    def step(self, action):
        assert action[6] in (1.0, -1.0)
        self.n += 1
        self.x = min(self.x + 0.02, 0.2) if self.moving else 0.0
        return reading(self.x)

    def move_hand(self, action):
        self.hand += 1
        return reading(self.x)


class FakeMover:
    units = "calvin"

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def act(self, obs, text):
        return np.array([1.0, 0, 0, 0, 0, 0, 1.0])


def test_official_chains():
    test, practice = chains(TEST), chains(PRACTICE)
    assert len(test) == 1000 and len(practice) == 300
    # the first chain of CALVIN's test, as in its published logs
    assert test[0].tasks == ("rotate_blue_block_right", "move_slider_right",
                             "lift_red_block_slider", "place_in_slider",
                             "turn_off_lightbulb")  # fmt: skip
    assert len({t for c in test for t in c.tasks}) == 34
    assert all(len(c.tasks) == 5 and len(c.scene) == 24 for c in test + practice)


def test_practice_is_not_in_the_test():
    test = chains(TEST)
    assert not {c.scene for c in test} & {c.scene for c in chains(PRACTICE)}


def test_start_scene():
    assert fnv1("hello world") == 2805756500
    state = {"lightbulb": 1, "led": 0, "slider": "left", "drawer": "open", "red_block": "table",
             "blue_block": "slider_left", "pink_block": "slider_right", "grasped": 0}  # fmt: skip
    s = start_scene(state)
    assert s == start_scene(state) != start_scene(state, variant=1)
    assert s[:6] == [0.28, 0.22, 0, 0.088, 1, 0]
    assert s[12:14] == pytest.approx([-0.2408, 0.0924], abs=1e-3)


def test_every_instruction_is_understood_and_known():
    facts = calvin_knowledge().about("object")[0]
    for c in chains(TEST):
        for t in c.tasks:
            step = parse_step(instruction(t))
            assert step, t
            for name in filter(None, (step.obj, step.target)):
                assert facts.vector(name)[-1], name
    assert parse_step("sing a song") is None


def test_score_is_calvins():
    s = ev.score([5, 0, 2, 1])
    assert s["in_a_row"] == [0.75, 0.5, 0.25, 0.25, 0.25] and s["average"] == 2.0


def test_chain_stops_at_the_first_failure():
    c = chains(PRACTICE)[0]
    sim = FakeSim({c.tasks[0]: 3, c.tasks[1]: 4})
    r = ev.run_chain(sim, FakeMover(), c, None, max_steps=20)
    assert r["solved"] == 2
    assert [(s["success"], s["steps"]) for s in r["subtasks"]] == [(1, 3), (1, 4), (0, 20)]


def test_memory_lasts_for_the_chain_and_recovery_uses_the_same_steps():
    c = chains(PRACTICE)[0]
    sim, mover = FakeSim({c.tasks[0]: 3}), FakeMover()
    r = ev.run_chain(sim, mover, c, follow_rules, max_steps=120)
    second = r["subtasks"][1]
    assert second["steps"] == 120 and second["started_at"] == 3
    assert second["events"].get("stuck") and sim.hand > 0
    assert mover.resets > 2  # asked for a new plan after the arm was moved
    json.dumps(r["subtasks"])


def test_previous_instructions_are_shown_as_finished():
    obs = reading()
    ctx = CalvinContext("grasp and lift the red block", obs, follow_rules, 360)
    ctx.next_step("store the grasped block in the drawer")
    steps = {t.subject: t.numbers for t in ctx.observe(obs) if t.kind == "step"}
    assert steps["grasp and lift the red block"]["finished_once"] == 1
    assert steps["store the grasped block in the drawer"]["current"] == 1


@pytest.mark.parametrize(
    "text,keeps",
    [("store the grasped block in the drawer", True), ("close the drawer", False)],
)
def test_starting_again_keeps_a_block_that_must_be_placed(text, keeps):
    obs = reading(width=0.04)
    ctx = CalvinContext(text, obs, follow_rules, 360)
    ctx.holding = True
    ctx._apply(f"start {text}", "stuck")
    far = reading(x=0.3, width=0.04)
    move = ctx.recovery(far)
    assert move is not None and (move[6] > 0) == keeps


def test_published_action_schedule():
    asked = []

    def ask():
        asked.append(1)
        return np.full((8, 7), 0.0) + np.arange(8)[:, None] + 100 * len(asked)

    s = Smoother()
    got = [s.next(ask)[0] for _ in range(11)]
    assert len(asked) == 4  # three per ten steps, then a new cycle
    assert got[0] == 100
    assert got[1] == np.mean([101, 200])
    assert got[2] == got[3] == np.mean([102, 201, 300])  # the published repeat
    assert got[8] == np.mean([207, 306]) and got[9] == 307
    assert got[10] == 400


def test_picture_preparation():
    plain = prepare_image(np.full((200, 200, 3), 90, np.uint8))
    assert plain.shape == (224, 224, 3) and abs(plain.astype(int) - 90).max() <= 2
    ramp = np.repeat(np.linspace(0, 255, 200)[None, :, None], 200, 0).repeat(3, 2).astype(np.uint8)
    row = prepare_image(ramp)[112, :, 0]
    assert 4 < row[0] < 12 and 243 < row[-1] < 251  # the middle 90% of the area


def test_settings_cannot_be_mixed(tmp_path):
    ev.check_same_run(tmp_path, {"context": "off"})
    ev.check_same_run(tmp_path, {"context": "off"})
    with pytest.raises(SystemExit):
        ev.check_same_run(tmp_path, {"context": "rules"})


def test_smallest_cover():
    assert smallest_cover({0: {"a"}, 1: {"a", "b"}, 2: {"c"}}) == [1, 2]


def test_training_examples_from_a_chain():
    from apps.libero.train_core import examples

    c = chains(PRACTICE)[0]
    sim = FakeSim({c.tasks[0]: 70}, moving=False)
    r = ev.run_chain(sim, FakeMover(), c, Collector(seed=1), max_steps=150)
    r |= {"trial": 7, "frames": [f"{i}.jpg" for i in range(len(r["frames"]))]}
    r = json.loads(json.dumps(r))
    data = examples(r, "x")
    assert len(data) == sum(len(s["decisions"]) for s in r["subtasks"])
    first = [e for e in data if e.text == r["subtasks"][0]["instruction"]]
    assert first[-1].finished and not any(e.finished for e in first[:-1])
    assert not any(e.finished for e in data[len(first) :])
    with pytest.raises(SystemExit):
        examples(r | {"split": "test"}, "x")


def test_simulator_moves_and_goal_checks():
    pytest.importorskip("pybullet")
    from apps.calvin.simulator import SIBLING, CalvinSim
    from apps.calvin.verify_inputs import check_goals

    if not SIBLING.exists():
        pytest.skip("CALVIN is not installed")
    sim = CalvinSim()
    obs = sim.reset(chains(PRACTICE)[0].scene)
    start = obs["robot0_eef_pos"]
    for _ in range(20):
        obs = sim.move_hand([0.3, 0.3, -0.3, 0, 0, 0, 1])
    assert (np.sign(obs["robot0_eef_pos"] - start) == [1, 1, -1]).all()
    assert obs["robot0_gripper_qpos"][0] < 0.005  # 1 closes, as in LIBERO
    assert not check_goals(sim)
    sim.close()
